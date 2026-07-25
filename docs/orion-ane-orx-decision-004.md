# ORX Decision 004: Sequence-Packed Depth-Layer Graph Live Test

Date: 2026-07-25
Status: **proposed** — authorizes 1 compile to test the ORX-103 sequence-pack
graph on the live ANE. Flips to **pass** if it compiles + produces finite
output; **failed-design** if rejected.

## Plain-English summary

Channel-pack failed (ORX-003). Sequence-pack is the next candidate — it packs
both voice-guidance branches along the sequence axis instead of the channel
axis, reusing all existing weights unchanged. The graph is built and passed
all free (compiler-only) checks. This decision authorizes 1 chip test to see
if it actually compiles and runs.

## Question

Does the M5 Pro ANE accept a full sequence-packed depth-layer graph at seq=64
(two branches at [0,32) and [32,64), production dim 1024, block-diagonal
causal mask, duplicated RoPE tables)?

## Budget

11/10 exhausted. This is the 12th attempt (user-authorized override #2, same
session). Expected 1 compile, 0 on rejection. Max 1.

## Command

```
cd /Users/dekal/tooling/Orion && \
VOXTREAM_PROBE_KIND=seq_pack VOXTREAM_PROBE_CHANNELS=1024 \
VOXTREAM_PROBE_SEQ=64 ./build/tests/test_voxtream_probe_channels
```

## Result: TBD
## Decision: TBD
