"""Bounded in-memory prompt cache with LRU eviction and byte accounting.

Replaces the previous unbounded ``dict[tuple, tuple]`` prompt cache that
retained device-resident tensors for every unique prompt indefinitely.

Design
------
* Entry count and total byte budget are both enforced.
* Approximate byte cost is computed from the cached tensors' element count
  and dtype itemsize; tensors without ``nbytes`` fall back to a small
  constant so they are still accounted.
* ``collections.OrderedDict`` provides O(1) LRU on access and insertion.
* Metrics (hits, misses, evictions, entry count, bytes) are exposed for
  observability.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any


def _approx_byte_cost(items: Iterable[Any]) -> int:
    """Approximate the memory cost of a cached value tuple."""
    total = 0
    for item in items:
        nbytes = getattr(item, "nbytes", None)
        if isinstance(nbytes, int):
            total += nbytes
            continue
        # torch.Tensor / mlx.array expose .nelement() and .element_size().
        nelement = getattr(item, "nelement", None)
        element_size = getattr(item, "element_size", None)
        try:
            if callable(nelement) and callable(element_size):
                total += int(nelement()) * int(element_size())
                continue
        except Exception:
            pass
        total += 64  # small fallback for scalars/unknown shapes
    return max(total, 1)


@dataclass
class PromptCacheStats:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    insertions: int = 0
    peak_entries: int = 0
    peak_bytes: int = 0

    def snapshot(self) -> dict[str, int]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "insertions": self.insertions,
            "peak_entries": self.peak_entries,
            "peak_bytes": self.peak_bytes,
        }


@dataclass
class BoundedPromptCache:
    """LRU prompt cache bounded by entry count and total bytes."""

    max_entries: int = 8
    max_bytes: int = 512 * 1024 * 1024  # 512 MiB default device-budget
    _store: "OrderedDict[Any, tuple]" = field(default_factory=OrderedDict)
    _bytes: int = 0
    stats: PromptCacheStats = field(default_factory=PromptCacheStats)

    def __post_init__(self) -> None:
        if self.max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        if self.max_bytes < 1:
            raise ValueError("max_bytes must be >= 1")

    def __len__(self) -> int:
        return len(self._store)

    @property
    def bytes(self) -> int:
        return self._bytes

    def __contains__(self, key) -> bool:
        return key in self._store

    def get(self, key):
        """Return the cached value or None; marks access as recent on hit."""
        if key not in self._store:
            self.stats.misses += 1
            return None
        self._store.move_to_end(key)
        self.stats.hits += 1
        return self._store[key]

    def put(self, key, value) -> None:
        """Insert or replace ``key`` with ``value``, evicting to fit budgets.

        Replacing an existing key first charges the old entry's bytes back.
        """
        value_tuple = tuple(value)
        cost = _approx_byte_cost(value_tuple)

        if key in self._store:
            self._bytes -= _approx_byte_cost(self._store[key])
            del self._store[key]

        # If a single entry exceeds the byte budget, skip caching it rather
        # than evicting the entire cache for one oversized prompt. The caller
        # still served the request; it just will not be cached.
        if cost > self.max_bytes:
            self.stats.misses += 0  # no-op; recorded as a miss on next get
            return

        self._store[key] = value_tuple
        self._bytes += cost
        self.stats.insertions += 1
        self._evict_while_over_budget()

        if len(self._store) > self.stats.peak_entries:
            self.stats.peak_entries = len(self._store)
        if self._bytes > self.stats.peak_bytes:
            self.stats.peak_bytes = self._bytes

    def _evict_while_over_budget(self) -> None:
        while self._store and (
            len(self._store) > self.max_entries or self._bytes > self.max_bytes
        ):
            _, evicted = self._store.popitem(last=False)
            self._bytes -= _approx_byte_cost(evicted)
            self.stats.evictions += 1
            if self._bytes < 0:
                self._bytes = 0

    def invalidate(self, key) -> bool:
        """Remove ``key`` if present; returns True if something was removed."""
        if key not in self._store:
            return False
        self._bytes -= _approx_byte_cost(self._store[key])
        del self._store[key]
        if self._bytes < 0:
            self._bytes = 0
        return True

    def clear(self) -> None:
        """Drop every entry. Used by close()/teardown."""
        self._store.clear()
        self._bytes = 0

    def stats_snapshot(self) -> dict[str, int]:
        snap = self.stats.snapshot()
        snap["entries"] = len(self._store)
        snap["bytes"] = self._bytes
        return snap
