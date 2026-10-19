"""Portable numerical contracts for the fixed-shape Orion depth-layer graph.

These fixtures are deliberately small and use an independent head-by-head
reference alongside the vectorized graph decomposition. They verify layer math
before a private-ANE compile is attempted; they do not claim ANE parity.
"""

from __future__ import annotations

import numpy as np
import pytest


pytestmark = pytest.mark.unit


EPSILON = np.float32(1e-5)


def _weights() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(41)
    dim, hidden = 16, 24
    return {
        "rms1": rng.normal(size=dim).astype(np.float32),
        "wq": rng.normal(size=(dim, dim)).astype(np.float32),
        "wk": rng.normal(size=(8, dim)).astype(np.float32),
        "wv": rng.normal(size=(8, dim)).astype(np.float32),
        "wo": rng.normal(size=(dim, dim)).astype(np.float32),
        "rms2": rng.normal(size=dim).astype(np.float32),
        "w1": rng.normal(size=(hidden, dim)).astype(np.float32),
        "w2": rng.normal(size=(dim, hidden)).astype(np.float32),
        "w3": rng.normal(size=(hidden, dim)).astype(np.float32),
    }


def _rmsnorm(x: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return x * scale / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPSILON)


def _scaled_inv_frequency(pair_index: np.ndarray, head_dim: int) -> np.ndarray:
    base = np.float32(500_000.0)
    frequency = np.float32(1.0) / np.power(base, pair_index * 2 / head_dim)
    wavelength = np.float32(2.0 * np.pi) / frequency
    low_wavelength = np.float32(8_192 / 4)
    high_wavelength = np.float32(8_192 / 1)
    smooth = (np.float32(8_192) / wavelength - 1) / 3
    scaled = frequency / np.float32(32)
    return np.where(wavelength < low_wavelength, frequency,
                    np.where(wavelength > high_wavelength, scaled,
                             (1 - smooth) * scaled + smooth * frequency))


def _rope_graph(x: np.ndarray) -> np.ndarray:
    positions = np.arange(x.shape[0], dtype=np.float32)[:, None, None]
    frequencies = _scaled_inv_frequency(np.arange(x.shape[-1] // 2, dtype=np.float32), x.shape[-1])
    angle = positions * frequencies
    pairs = x.reshape(x.shape[0], x.shape[1], x.shape[-1] // 2, 2)
    even, odd = pairs[..., 0], pairs[..., 1]
    return np.stack(
        (even * np.cos(angle) - odd * np.sin(angle), odd * np.cos(angle) + even * np.sin(angle)),
        axis=-1,
    ).reshape(x.shape)


def _rope_reference(x: np.ndarray) -> np.ndarray:
    output = np.empty_like(x)
    frequencies = _scaled_inv_frequency(np.arange(x.shape[-1] // 2, dtype=np.float32), x.shape[-1])
    for token in range(x.shape[0]):
        for head in range(x.shape[1]):
            for pair, frequency in enumerate(frequencies):
                angle = token * frequency
                even, odd = x[token, head, pair * 2 : pair * 2 + 2]
                output[token, head, pair * 2] = even * np.cos(angle) - odd * np.sin(angle)
                output[token, head, pair * 2 + 1] = odd * np.cos(angle) + even * np.sin(angle)
    return output


def _causal_softmax(scores: np.ndarray) -> np.ndarray:
    mask = np.triu(np.ones(scores.shape[-2:], dtype=bool), 1)
    masked = np.where(mask, -np.inf, scores)
    shifted = masked - np.max(masked, axis=-1, keepdims=True)
    probabilities = np.exp(shifted)
    return probabilities / np.sum(probabilities, axis=-1, keepdims=True)


def _layer_vectorized(x: np.ndarray, w: dict[str, np.ndarray]) -> np.ndarray:
    normalized = _rmsnorm(x, w["rms1"])
    q = _rope_graph((normalized @ w["wq"].T).reshape(-1, 4, 4))
    k = _rope_graph((normalized @ w["wk"].T).reshape(-1, 2, 4))
    v = (normalized @ w["wv"].T).reshape(-1, 2, 4)
    q = q.reshape(x.shape[0], 2, 2, 4).transpose(1, 2, 0, 3)
    k = k.transpose(1, 0, 2)[:, None]
    v = v.transpose(1, 0, 2)[:, None]
    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(np.float32(4.0))
    context = _causal_softmax(scores) @ v
    attention = context.transpose(2, 0, 1, 3).reshape(x.shape[0], 16)
    residual = x + attention @ w["wo"].T
    mlp_input = _rmsnorm(residual, w["rms2"])
    left = mlp_input @ w["w1"].T
    right = mlp_input @ w["w3"].T
    mlp = (left / (1.0 + np.exp(-left)) * right) @ w["w2"].T
    return residual + mlp


def _layer_reference(x: np.ndarray, w: dict[str, np.ndarray]) -> np.ndarray:
    normalized = _rmsnorm(x, w["rms1"])
    q = _rope_reference((normalized @ w["wq"].T).reshape(-1, 4, 4))
    k = _rope_reference((normalized @ w["wk"].T).reshape(-1, 2, 4))
    v = (normalized @ w["wv"].T).reshape(-1, 2, 4)
    attention = np.empty_like(q)
    for query_head in range(4):
        key_head = query_head // 2
        for token in range(x.shape[0]):
            scores = q[token, query_head] @ k[: token + 1, key_head].T
            probabilities = np.exp(scores / np.sqrt(np.float32(4.0)) - np.max(scores / np.sqrt(np.float32(4.0))))
            probabilities /= probabilities.sum()
            attention[token, query_head] = probabilities @ v[: token + 1, key_head]
    residual = x + attention.reshape(x.shape[0], 16) @ w["wo"].T
    mlp_input = _rmsnorm(residual, w["rms2"])
    left = mlp_input @ w["w1"].T
    right = mlp_input @ w["w3"].T
    return residual + (left / (1.0 + np.exp(-left)) * right) @ w["w2"].T


@pytest.mark.parametrize(
    "input_kind",
    ["zero", "one_hot", "impulse", "constant", "random"],
)
def test_fixed_layer_math_matches_independent_reference(input_kind: str):
    if input_kind == "zero":
        hidden = np.zeros((4, 16), dtype=np.float32)
    elif input_kind == "one_hot":
        hidden = np.zeros((4, 16), dtype=np.float32)
        hidden[0, 3] = 1.0
    elif input_kind == "impulse":
        hidden = np.zeros((4, 16), dtype=np.float32)
        hidden[2, :] = 1.0
    elif input_kind == "constant":
        hidden = np.full((4, 16), 0.25, dtype=np.float32)
    else:
        hidden = np.random.default_rng(9).normal(size=(4, 16)).astype(np.float32)
    weights = _weights()
    actual = _layer_vectorized(hidden, weights)
    expected = _layer_reference(hidden, weights)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)


def test_scaled_inv_frequency_matches_production_constants():
    from voxtream.backends.orion.blobs import _llama3_scaled_inv_freq

    head_dim = 16
    half_dim = head_dim // 2
    test_freq = _scaled_inv_frequency(np.arange(half_dim, dtype=np.float32), head_dim)
    prod_freq = _llama3_scaled_inv_freq(half_dim)
    np.testing.assert_allclose(test_freq, prod_freq, rtol=1e-6, atol=1e-7)
