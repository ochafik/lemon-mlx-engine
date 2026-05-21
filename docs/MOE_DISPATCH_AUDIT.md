# MoE expert-dispatch audit

**Date**: 2026-05-22 · **Branch**: `feat/batched-expert-dispatch` · **Context**: I6 from
`LEMON_MLX_IMPROVEMENTS.md`. Goal: determine if `SwitchGLU` actually issues
M=1 per-token dispatches as claimed in `SESSION_SUMMARY.md` "Remaining Work #1",
and whether MLX core already batches per expert internally for us.

## TL;DR

| Backend | Path | Batched per expert? | Activation in lemon today |
|---|---|---|---|
| Metal | `gather_qmm_rhs` | YES (sorted indices fast-path) | Only when `indices.size() >= 64`; lemon's `do_sort` gate keeps decode (size=k) out |
| Metal | `gather_qmm` (general) | NO — per-(lhs,rhs) loop over tile launches | Hit on decode and very-small prefill |
| CPU   | `_bs_qmm_dispatch_typed` | NO — `for (i = 0; i < lhs_indices.size(); i++) _qmm_dispatch_typed(...)` | Always |
| ROCm  | expert-grouped prefill kernel (lemonade-sdk) | YES | Always — `0ec6b45f` in `lemon-mlx-core-amd` |

So I6's claim — "current SwitchGLU expands all tokens to individual M=1
`gather_qmm` calls (600 dispatches)" — is **half right**:

1. **Metal prefill with ≥64 token-expert pairs**: MLX already batches per
   expert internally via `gather_qmm_rhs` once we set
   `sorted_indices=true`. lemon does this for `indices.size() >= 64`. So
   batched prefill on Metal is already on the optimized path; nothing
   for lemon to do at the application layer.

2. **Metal decode (T=1, k=4 ⇒ size=4)**: lemon skips the sort because
   the threshold is 64. The hot loop in `_bs_qmm_dispatch_typed`
   (CPU) / per-expert tile dispatch (Metal `gather_qmm`) runs with one
   GEMV per (token, expert) pair. For T=1, k=4 that's only 4 dispatches
   per layer — not 600. The original 600-dispatch number from
   `SESSION_SUMMARY.md` was prefill on ROCm before the
   `0ec6b45f` expert-grouped-prefill kernel landed.

3. **CPU prefill**: this is the real win zone. The MLX CPU GatherQMM
   dispatcher (`mlx/backend/cpu/quantized.cpp:701`) is a literal
   `for i in lhs_indices.size(): _qmm_dispatch_typed(...)` — no
   batching per expert exists. With T=600, k=4 that's 2400 dispatches
   per layer per projection (×3 projections × num_layers).

## Evidence

### Lemon dispatch path (`src/common/switch_layers.cpp`)

`SwitchGLU::operator()` expands `x [B,L,D]` → `[B,L,1,1,D]` and routes:

```cpp
bool do_sort = (indices.size() >= 64);
// Hit when B*L*k >= 64. For decode (L=1, k=4) → 4 < 64 → no sort.
```

Then each of `gate_proj_/up_proj_/down_proj_` calls `gather_qmm` with the
expanded x. The CPU path of `gather_qmm` runs one M=1 dispatch per (lhs,
rhs) pair (`_bs_qmm_dispatch_typed`, `mlx/backend/cpu/quantized.cpp:701`).

### MLX Metal: `gather_qmm` fast-path triggers

`mlx/backend/metal/quantized.cpp:1483`:

```cpp
if (M == 1 && B >= 16 && right_sorted_ == true && B / E >= 4) {
  gather_qmm_rhs(...);  // single big kernel, walks x and w in tandem
  return;
}
```

`right_sorted_` is the `sorted_indices` argument from `mx::gather_qmm`.
For Qwen3-30B-A3B (E=128, k=8) prefill at T=600, B=4800. B/E=37.5 ≥ 4 → fast path.
For Qwen3-Coder-30B (E=128, k=8) decode T=1, B=8. B/E=0.06 → slow path (but only 8 dispatches/layer; not interesting).

### MLX CPU: no fast path exists

`mlx/backend/cpu/quantized.cpp:725-746`:

```cpp
for (int i = 0; i < lhs_indices.size(); i++) {
  ...
  _qmm_dispatch_typed<T>(out_ptr + i*M*N, x_ptr + ..., w_ptr + ..., M, N, K, ...);
}
```

The loop always does one matmul per (lhs, rhs) pair regardless of
sorting. M comes from `x.shape(-2)`, which is 1 in lemon's call. Sorting
buys nothing on CPU.

### ROCm: already batched

The lemonade-sdk fork of MLX added the expert-grouped prefill kernel for
GatherQMM (`0ec6b45f`). This is the source of the 3.4x prompt speedup
on Strix Halo. CPU and Metal don't have an equivalent.

## What lemon can/should change

Within the application layer (no MLX submodule edits this run):

**(a) Lower the `do_sort` threshold.** Setting it to ~4 lets decode
benefit from `gather_qmm_rhs` on Metal whenever `B >= 16 && B/E >= 4`
holds. Doesn't help decode at very small batch (most cases) but is a
zero-risk tightening for medium-T prefill that today falls below 64.

**(b) Application-level token-grouping for CPU prefill.** Replace
`SwitchGLU::operator()` with a routine that:

1. Gathers `active_experts = unique(indices)`.
2. For each `e ∈ active_experts`, selects `rows = where(indices == e)`.
3. Calls `quantized_matmul(x[rows], W[e], …)` — one quantized GEMM per
   expert with M = group size > 1.
4. Scatters results back via the precomputed inverse permutation.

In practice this is what `gather_qmm` does internally on Metal; we'd be
reimplementing the missing CPU equivalent at the C++ binding layer.
Cost: ~150 LoC plus a thoughtful inverse-permutation scheme to avoid
data movement.

**(c) Don't do (b) yet.** The Tier-2 estimate of 4h in
`LEMON_MLX_IMPROVEMENTS.md` understates the risk: the CPU dispatch
already pays the bulk of its time inside `_qmm_dispatch_typed` (matmul,
not dispatch overhead), so the dispatch-count reduction yields less
than the ROCm experience suggests. The right home for this fix is
upstream MLX `mlx/backend/cpu/quantized.cpp`, not lemon.

## Recommendation

1. **Land (a)** in this branch — one-line threshold tweak with a comment.
2. **Document** that (b) belongs in MLX core, not in lemon. Open an upstream
   issue against `mlx` referencing this audit.
3. **Skip the application-layer rewrite** in lemon. It would duplicate
   work that's already correct on Metal prefill and that the CPU dispatcher
   is the natural owner of.

## Files touched in this branch

- `docs/MOE_DISPATCH_AUDIT.md` (this file).
- `src/common/switch_layers.cpp` — lower `do_sort` threshold.
