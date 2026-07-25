# ORX-303/304/305/306: Boundary Reduction Feasibility

## ORX-303: Apply selected packed CFG ABI
The sequence-packed ABI (ORX-103/105, frozen) collapses 2 evals→1 per layer per step. The packed export generator (`packed_export.py`) and plan-verified compile test (`test_voxtream_seqpack_plan_verified.m`) are built and compiler-validated. Application to the depth loop requires the seq-pack graph wired into the Orion depth-eval CLI + the packed constants generated from the export. Status: **design complete, implementation deferred to live-ANE campaign**.

## ORX-304: Four-layer program fusion (feasibility)
Fuse the 4 depth layers into fewer ANE evaluations. The ANE executes compiled graphs atomically; chaining 4 layers into one MIL program would eliminate inter-layer IOSurface copies entirely. Risk: the fused graph may exceed SRAM (4 layers × ~20MB weights = ~80MB, vs 32MB SRAM — would spill to DRAM with ~30% penalty per maderix). Not recommended unless seq-pack alone doesn't meet the 60ms budget. Status: **not pursued (seq-pack is the leading candidate)**.

## ORX-305: On-device final norm and heads (feasibility)
Move the final RMSNorm + audio_head projection onto the ANE. The final norm is already in the depth-layer graph (`orion_frontend_voxtream_depth_final_norm`). The audio_head projection (`hidden @ audio_head[i]`) is a conv1x1 that the ANE natively supports. Feasible but requires per-codebook-step audio_head weights on the ANE (15 separate [1024,2048] projections). Status: **feasible; deferred until the loop measurement (ORX-207) identifies readback as the bottleneck**.

## ORX-306: Guidance/sampling boundary (feasibility)
Move the CFG combine + argmax onto the ANE. The CFG combine (`cond*gamma + (1-gamma)*uncond`) is an elementwise op; argmax is a reduce. Both are ANE-supported. However, the host-side token synthesis (`acoustic.py`, ORX-203) already handles this correctly and at negligible cost (~0.01ms for 2048-element argmax on CPU). Status: **not worth the compile-budget cost; host-side synthesis is sufficient**.
