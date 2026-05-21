// Copyright © 2026 — TurboQuant primitives (I5)
//
// TurboQuant = (1) orthonormal pre-rotation + (2) PolarQuant non-uniform
// scalar quantization + (3) optional QJL 1-bit residual sign correction.
//
// This header exposes the building blocks; the cache class lives in
// kv_cache.h (TurboQuantKVCache) and composes Hadamard rotation
// (`hadamard_rotate` in kv_cache.h) with these primitives.
//
// The mlx-vlm-private reference (`mlx_vlm/turboquant.py`, ~6.3k LoC) ships a
// recursive pairwise polar codec with angle codebooks drawn from the
// `sin(2θ)^(2^(L-1)-1)` distribution. We extract the algorithm essence:
// after rotation, marginal channel distributions are approximately Gaussian,
// so quantizing with Gaussian-CDF-matched (non-uniform) levels beats
// uniform-grid affine quant. That is the "polar" property — the codebook
// is matched to the data's distribution rather than its range.
//
// All public APIs use MLX primitives; `mx::compile` can fuse the small ops
// into a single kernel at runtime. No custom Metal.

#pragma once

#include <mlx/mlx.h>
#include <cstdint>
#include <vector>

namespace mlx_lm {

// PolarQuant encoded form. The shape conventions follow the rest of the KV
// cache code: the "groups" axis runs along the head_dim, with one scale per
// group. `signs` is optional QJL residual-sign correction (length D/8 bytes
// per row when present, empty array when QJL is disabled).
struct PolarQuantTuple {
    mlx::core::array codes;   // uint32 indices into the Gaussian codebook,
                              // shape: [..., D]
    mlx::core::array scales;  // per-group scale (sqrt of mean squared after
                              // rotation), shape: [..., D / group_size]
    mlx::core::array signs;   // optional QJL 1-bit residual signs, packed
                              // uint32, shape: [..., qjl_words] or empty
};

// Compile-time max codebook size (4-bit → 16 levels). We support 1..8 bits.
// The codebook is a function of `bits` only — it's constructed once per
// (bits) value and cached by `polar_codebook(bits)`.
//
// Returns a [2^bits] float32 array of centroids in standard Gaussian units;
// to dequantize a code k for a group with scale σ, the reconstructed value
// is `centroids[k] * σ`. Centroids use the inverse Gaussian CDF at the
// midpoint of each quantile bucket: `Φ⁻¹((k + 0.5) / 2^bits)`. This is the
// minimum-distortion centroid set for a uniform-density input bucket on a
// Gaussian source (the so-called "Lloyd-Max seed").
mlx::core::array polar_codebook(int bits);

// Non-uniform Gaussian-matched quantization along the last axis.
//
// Inputs:
//   x          : float tensor [..., D] (typically post-Hadamard activations).
//   bits       : 1..8.
//   group_size : the last-axis is reshaped into groups; one scale per group.
//                Must divide D.
// Outputs (in `out`):
//   codes  : uint32 [..., D]
//   scales : float [..., D/group_size]
PolarQuantTuple polar_quantize(
    const mlx::core::array& x,
    int bits,
    int group_size);

// Inverse of polar_quantize. Signs (if non-empty) are XORed back as a 1-bit
// correction term on top of the codebook reconstruction; see qjl_correction.
mlx::core::array polar_dequantize(
    const PolarQuantTuple& q,
    int bits,
    int group_size);

// QJL 1-bit bias correction. Given the original `x` and the lossy
// reconstruction `x_hat = polar_dequantize(polar_quantize(x))`, store one
// sign bit per element capturing whether the residual `x - x_hat` is
// positive. At dequant time we apply a tiny ± offset scaled by the codebook
// step. This wipes the systematic bias from rounding to centroids.
//
// Returns the packed uint32 signs tensor (length D/32 uint32 words per row).
mlx::core::array qjl_correction(
    const mlx::core::array& x_original,
    const mlx::core::array& x_reconstructed);

// Helper: reverse of qjl_correction's sign packing — returns ±1 floats with
// the same shape as x_reconstructed, ready to multiply by a half-step offset.
mlx::core::array qjl_apply(
    const mlx::core::array& signs_packed,
    const mlx::core::Shape& target_shape);
// (mlx::core::Shape == std::vector<int>; pass dims of the original tensor
// for which signs were computed.)

// Step size used by qjl_apply — half the gap between adjacent codebook
// centroids at the codebook midpoint, in σ units. Caller must multiply by
// the per-group scale to get the additive correction in original units.
float polar_qjl_step(int bits);

} // namespace mlx_lm
