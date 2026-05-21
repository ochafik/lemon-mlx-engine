// Copyright © 2024-2025 Apple Inc. — Ported to C++

#include <mlx-lm/common/kv_cache.h>
#include <mlx-lm/common/turboquant.h>
#include <mlx/mlx.h>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

// Direct GPU KV cache write — bypasses MLX's functional array model.
// Implemented in ROCm eval.cpp; only available on GPU backend.
extern "C" void mlx_gpu_memcpy_async(void* dst, const void* src, size_t bytes);

// Weak symbol so non-ROCm builds link without the implementation.
__attribute__((weak)) void mlx_gpu_memcpy_async(void*, const void*, size_t) {}

namespace {

bool is_gpu_backend() {
    return mlx::core::default_device() == mlx::core::Device::gpu;
}

// Write new_data into buffer at [offset] along axis 2, in-place via GPU memcpy.
// buffer: [B, H, capacity, D], new_data: [B, H, n, D] — must be contiguous.
// Only copies n*D elements per (B,H) slice — O(n) not O(capacity).
void kv_write_inplace(
    mlx::core::array& buffer,
    const mlx::core::array& new_data,
    int offset) {
  namespace mx = mlx::core;

  mx::eval(new_data);

  int B = buffer.shape(0);
  int H = buffer.shape(1);
  int D = buffer.shape(3);
  int capacity = buffer.shape(2);
  int n = new_data.shape(2);
  size_t elem_size = mx::size_of(buffer.dtype());
  size_t slice_bytes = static_cast<size_t>(n) * D * elem_size;

  for (int b = 0; b < B; b++) {
    for (int h = 0; h < H; h++) {
      size_t dst_off = ((static_cast<size_t>(b) * H + h) * capacity + offset) * D * elem_size;
      size_t src_off = (static_cast<size_t>(b) * H + h) * n * D * elem_size;

      auto* dst = static_cast<char*>(buffer.data<void>()) + dst_off;
      auto* src = static_cast<const char*>(new_data.data<void>()) + src_off;

      mlx_gpu_memcpy_async(dst, src, slice_bytes);
    }
  }
}
} // anonymous namespace

namespace mlx_lm {

namespace mx = mlx::core;

// --- create_causal_mask ---

mlx::core::array create_causal_mask(
    int n, int offset, std::optional<int> window_size)
{
    auto rinds = mx::arange(0, offset + n, mx::int32);
    auto linds = (offset != 0)
        ? mx::arange(offset, offset + n, mx::int32)
        : rinds;
    linds = mx::expand_dims(linds, 1);
    rinds = mx::expand_dims(rinds, 0);
    auto mask = mx::greater_equal(linds, rinds);
    if (window_size.has_value()) {
        auto ws = mx::array(window_size.value(), mx::int32);
        mask = mx::logical_and(mask, mx::less(linds, mx::add(rinds, ws)));
    }
    return mask;
}

// --- KVCacheSimple ---

std::pair<mlx::core::array, mlx::core::array>
KVCacheSimple::update_impl(
    const mlx::core::array& new_keys,
    const mlx::core::array& new_values)
{
    int n_new = new_keys.shape(2);

    if (!keys_.has_value()) {
        int B = new_keys.shape(0);
        int H = new_keys.shape(1);
        int D = new_keys.shape(3);
        int alloc_len = std::max(n_new, initial_capacity_);

        keys_ = mx::zeros({B, H, alloc_len, D}, new_keys.dtype());
        values_ = mx::zeros({B, H, alloc_len, D}, new_values.dtype());

        // Write initial K/V into position 0
        keys_ = mx::slice_update(keys_.value(), new_keys,
            mx::Shape{0, 0, 0, 0}, mx::Shape{B, H, n_new, D});
        values_ = mx::slice_update(values_.value(), new_values,
            mx::Shape{0, 0, 0, 0}, mx::Shape{B, H, n_new, D});

        offset_ = n_new;
        return {mx::slice(keys_.value(), mx::Shape{0,0,0,0}, mx::Shape{B,H,n_new,D}),
                mx::slice(values_.value(), mx::Shape{0,0,0,0}, mx::Shape{B,H,n_new,D})};
    }

    int B = keys_.value().shape(0);
    int H = keys_.value().shape(1);
    int D = keys_.value().shape(3);
    int current_alloc = keys_.value().shape(2);

    if (offset_ + n_new <= current_alloc) {
        keys_ = mx::slice_update(keys_.value(), new_keys,
            mx::Shape{0, 0, offset_, 0}, mx::Shape{B, H, offset_ + n_new, D});
        values_ = mx::slice_update(values_.value(), new_values,
            mx::Shape{0, 0, offset_, 0}, mx::Shape{B, H, offset_ + n_new, D});
        offset_ += n_new;
        return {mx::slice(keys_.value(), mx::Shape{0,0,0,0}, mx::Shape{B,H,offset_,D}),
                mx::slice(values_.value(), mx::Shape{0,0,0,0}, mx::Shape{B,H,offset_,D})};
    }

    int new_alloc = std::max(current_alloc * 2, offset_ + n_new);
    auto new_k = mx::zeros({B, H, new_alloc, D}, keys_.value().dtype());
    auto new_v = mx::zeros({B, H, new_alloc, D}, values_.value().dtype());

    // Copy existing data + append new
    new_k = mx::slice_update(new_k,
        mx::slice(keys_.value(), mx::Shape{0,0,0,0}, mx::Shape{B,H,offset_,D}),
        mx::Shape{0,0,0,0}, mx::Shape{B,H,offset_,D});
    new_v = mx::slice_update(new_v,
        mx::slice(values_.value(), mx::Shape{0,0,0,0}, mx::Shape{B,H,offset_,D}),
        mx::Shape{0,0,0,0}, mx::Shape{B,H,offset_,D});

    new_k = mx::slice_update(new_k, new_keys,
        mx::Shape{0,0,offset_,0}, mx::Shape{B,H,offset_+n_new,D});
    new_v = mx::slice_update(new_v, new_values,
        mx::Shape{0,0,offset_,0}, mx::Shape{B,H,offset_+n_new,D});

    keys_ = new_k;
    values_ = new_v;
    offset_ += n_new;
    return {mx::slice(keys_.value(), mx::Shape{0,0,0,0}, mx::Shape{B,H,offset_,D}),
            mx::slice(values_.value(), mx::Shape{0,0,0,0}, mx::Shape{B,H,offset_,D})};
}

int KVCacheSimple::trim_impl(int n) {
    if (!keys_.has_value() || n <= 0) return 0;

    int seq_len = keys_.value().shape(2);
    int to_trim = std::min(n, seq_len);

    if (to_trim == seq_len) {
        keys_ = std::nullopt;
        values_ = std::nullopt;
    } else {
        keys_ = mx::slice(keys_.value(), mx::Shape{0, 0, 0, 0},
                           {keys_.value().shape(0), keys_.value().shape(1),
                            seq_len - to_trim, keys_.value().shape(3)});
        values_ = mx::slice(values_.value(), mx::Shape{0, 0, 0, 0},
                             {values_.value().shape(0), values_.value().shape(1),
                              seq_len - to_trim, values_.value().shape(3)});
    }

    offset_ -= to_trim;
    return to_trim;
}

// --- RotatingKVCache ---

std::pair<mlx::core::array, mlx::core::array>
RotatingKVCache::update_impl(
    const mlx::core::array& new_keys,
    const mlx::core::array& new_values)
{
    int n_new = new_keys.shape(2);

    if (!keys_.has_value()) {
        keys_ = new_keys;
        values_ = new_values;
        idx_ = n_new;
        offset_ = n_new;
        return {keys_.value(), values_.value()};
    }

    int current_len = keys_.value().shape(2);

    if (current_len + n_new <= max_size_) {
        keys_ = mx::concatenate({keys_.value(), new_keys}, 2);
        values_ = mx::concatenate({values_.value(), new_values}, 2);
        idx_ = current_len + n_new;
    } else {
        keys_ = mx::concatenate({keys_.value(), new_keys}, 2);
        values_ = mx::concatenate({values_.value(), new_values}, 2);

        int total = keys_.value().shape(2);
        if (total > max_size_) {
            int excess = total - max_size_;
            if (excess > 0 && keep_ < total) {
                auto prefix_k = mx::slice(keys_.value(), mx::Shape{0, 0, 0, 0},
                    {keys_.value().shape(0), keys_.value().shape(1), keep_, keys_.value().shape(3)});
                auto suffix_k = mx::slice(keys_.value(), {0, 0, keep_ + excess, 0},
                    {keys_.value().shape(0), keys_.value().shape(1), total, keys_.value().shape(3)});
                keys_ = mx::concatenate({prefix_k, suffix_k}, 2);

                auto prefix_v = mx::slice(values_.value(), mx::Shape{0, 0, 0, 0},
                    {values_.value().shape(0), values_.value().shape(1), keep_, values_.value().shape(3)});
                auto suffix_v = mx::slice(values_.value(), {0, 0, keep_ + excess, 0},
                    {values_.value().shape(0), values_.value().shape(1), total, values_.value().shape(3)});
                values_ = mx::concatenate({prefix_v, suffix_v}, 2);
            }
        }
        idx_ = keys_.value().shape(2);
    }

    offset_ += n_new;
    return {keys_.value(), values_.value()};
}

// --- QuantizedKVCache ---

static QuantizedKVCache::QTuple quantize_kv(
    const mx::array& tensor, int group_size, int bits)
{
    auto shape = tensor.shape();
    int B = shape[0], H = shape[1], T = shape[2], D = shape[3];
    auto flat = mx::reshape(tensor, {B * H * T, D});
    auto result = mx::quantize(flat, group_size, bits);
    auto& w = result[0]; auto& s = result[1]; auto& b = result[2];
    int packed_D = w.shape(1); int scales_D = s.shape(1);
    w = mx::reshape(w, {B, H, T, packed_D});
    s = mx::reshape(s, {B, H, T, scales_D});
    b = mx::reshape(b, {B, H, T, scales_D});
    return {w, s, b};
}

static mx::array dequantize_kv(
    const QuantizedKVCache::QTuple& qt, int group_size, int bits)
{
    auto shape = qt.weight.shape();
    int B = shape[0], H = shape[1], T = shape[2], packed_D = shape[3];
    auto flat_w = mx::reshape(qt.weight, {B * H * T, packed_D});
    auto flat_s = mx::reshape(qt.scales, {B * H * T, qt.scales.shape(3)});
    auto flat_b = mx::reshape(qt.biases, {B * H * T, qt.biases.shape(3)});
    auto deq = mx::dequantize(flat_w, flat_s, flat_b, group_size, bits);
    int D = deq.shape(1);
    return mx::reshape(deq, {B, H, T, D});
}

std::pair<mx::array, mx::array>
QuantizedKVCache::update_impl(
    const mx::array& new_keys,
    const mx::array& new_values)
{
    auto qk = quantize_kv(new_keys, group_size_, bits_);
    auto qv = quantize_kv(new_values, group_size_, bits_);

    if (keys_.has_value()) {
        keys_ = QTuple{
            mx::concatenate({keys_->weight, qk.weight}, 2),
            mx::concatenate({keys_->scales, qk.scales}, 2),
            mx::concatenate({keys_->biases, qk.biases}, 2)
        };
        values_ = QTuple{
            mx::concatenate({values_->weight, qv.weight}, 2),
            mx::concatenate({values_->scales, qv.scales}, 2),
            mx::concatenate({values_->biases, qv.biases}, 2)
        };
    } else {
        keys_ = qk;
        values_ = qv;
    }

    offset_ += new_keys.shape(2);
    return {dequantize_kv(keys_.value(), group_size_, bits_),
            dequantize_kv(values_.value(), group_size_, bits_)};
}

QuantizedKVCache QuantizedKVCache::from_simple(
    const KVCacheSimple& simple, int group_size, int bits)
{
    QuantizedKVCache qc(group_size, bits);
    qc.offset_ = simple.offset();
    if (simple.raw_keys().has_value())
        qc.keys_ = quantize_kv(simple.raw_keys().value(), group_size, bits);
    if (simple.raw_values().has_value())
        qc.values_ = quantize_kv(simple.raw_values().value(), group_size, bits);
    return qc;
}

// --- Walsh-Hadamard primitive (I9) ---
//
// Apply the orthonormal Walsh-Hadamard transform along the last axis. MLX's
// mx::hadamard_transform with the default scale 1/sqrt(D) makes H its own
// inverse, so a single call is used for both forward rotation (pre-quant)
// and inverse rotation (post-dequant). Implementation note: MLX requires
// the last dim D = 2^k or 2^k * m for m ∈ {12, 20, 28}. Typical head dims
// (64, 128) and group sizes are powers of 2.
mx::array hadamard_rotate(const mx::array& x) {
    return mx::hadamard_transform(x);
}

mx::array hadamard_inverse(const mx::array& x) {
    // H_orthonormal is its own inverse (H = H^T, H * H / N = I, with the
    // 1/sqrt(N) factor baked in by hadamard_transform's default).
    return mx::hadamard_transform(x);
}

// --- HadamardKVCache (I9) ---

// Quantize after pre-rotating the last (head_dim) axis with H.
static HadamardKVCache::QTuple hadamard_quantize_kv(
    const mx::array& tensor, int group_size, int bits)
{
    auto rotated = mx::hadamard_transform(tensor);
    auto shape = rotated.shape();
    int B = shape[0], H = shape[1], T = shape[2], D = shape[3];
    auto flat = mx::reshape(rotated, {B * H * T, D});
    auto result = mx::quantize(flat, group_size, bits);
    auto& w = result[0]; auto& s = result[1]; auto& b = result[2];
    int packed_D = w.shape(1); int scales_D = s.shape(1);
    w = mx::reshape(w, {B, H, T, packed_D});
    s = mx::reshape(s, {B, H, T, scales_D});
    b = mx::reshape(b, {B, H, T, scales_D});
    return {w, s, b};
}

// Dequantize then inverse-rotate (H is its own inverse with orthonormal scale).
static mx::array hadamard_dequantize_kv(
    const HadamardKVCache::QTuple& qt, int group_size, int bits)
{
    auto shape = qt.weight.shape();
    int B = shape[0], H = shape[1], T = shape[2], packed_D = shape[3];
    auto flat_w = mx::reshape(qt.weight, {B * H * T, packed_D});
    auto flat_s = mx::reshape(qt.scales, {B * H * T, qt.scales.shape(3)});
    auto flat_b = mx::reshape(qt.biases, {B * H * T, qt.biases.shape(3)});
    auto deq = mx::dequantize(flat_w, flat_s, flat_b, group_size, bits);
    int D = deq.shape(1);
    auto reshaped = mx::reshape(deq, {B, H, T, D});
    return mx::hadamard_transform(reshaped);
}

std::pair<mx::array, mx::array>
HadamardKVCache::update_impl(
    const mx::array& new_keys,
    const mx::array& new_values)
{
    auto qk = hadamard_quantize_kv(new_keys, group_size_, bits_);
    auto qv = hadamard_quantize_kv(new_values, group_size_, bits_);

    if (keys_.has_value()) {
        keys_ = QTuple{
            mx::concatenate({keys_->weight, qk.weight}, 2),
            mx::concatenate({keys_->scales, qk.scales}, 2),
            mx::concatenate({keys_->biases, qk.biases}, 2)
        };
        values_ = QTuple{
            mx::concatenate({values_->weight, qv.weight}, 2),
            mx::concatenate({values_->scales, qv.scales}, 2),
            mx::concatenate({values_->biases, qv.biases}, 2)
        };
    } else {
        keys_ = qk;
        values_ = qv;
    }

    offset_ += new_keys.shape(2);
    return {hadamard_dequantize_kv(keys_.value(), group_size_, bits_),
            hadamard_dequantize_kv(values_.value(), group_size_, bits_)};
}

// --- TurboQuantKVCache (I5) ---
//
// TurboQuant = Walsh-Hadamard rotation + PolarQuant (Gaussian-CDF-matched
// non-uniform scalar codebook) ± QJL 1-bit residual sign correction.
//
// Layout matches HadamardKVCache: per-token rows of (codes, scales, signs)
// are concatenated along axis 2 (the time axis). The codes tensor has the
// same logical shape as the input KV [B, H, T, D]; the scales tensor has
// shape [B, H, T, D/group_size]; signs (if present) has [B, H, T, ⌈D/32⌉].

static TurboQuantKVCache::QTuple turboquant_kv(
    const mx::array& tensor, int group_size, int bits, bool use_qjl)
{
    auto rotated = mx::hadamard_transform(tensor);
    auto pq = polar_quantize(rotated, bits, group_size);

    mx::array signs = mx::zeros({0}, mx::uint32);
    if (use_qjl) {
        // Build a tentative reconstruction (no QJL) to compute residuals.
        auto codes_for_reco = pq.codes;
        PolarQuantTuple no_signs{
            codes_for_reco,
            pq.scales,
            mx::zeros({0}, mx::uint32),
        };
        auto reco = polar_dequantize(no_signs, bits, group_size);
        signs = qjl_correction(rotated, reco);
    }

    return TurboQuantKVCache::QTuple{
        std::move(pq.codes),
        std::move(pq.scales),
        std::move(signs),
    };
}

static mx::array turboquant_dequantize_kv(
    const TurboQuantKVCache::QTuple& qt, int group_size, int bits)
{
    PolarQuantTuple pq{qt.codes, qt.scales, qt.signs};
    auto rotated = polar_dequantize(pq, bits, group_size);
    return mx::hadamard_transform(rotated);
}

std::pair<mx::array, mx::array>
TurboQuantKVCache::update_impl(
    const mx::array& new_keys,
    const mx::array& new_values)
{
    auto qk = turboquant_kv(new_keys, group_size_, bits_, use_qjl_);
    auto qv = turboquant_kv(new_values, group_size_, bits_, use_qjl_);

    if (keys_.has_value()) {
        QTuple k{
            mx::concatenate({keys_->codes,  qk.codes},  2),
            mx::concatenate({keys_->scales, qk.scales}, 2),
            // For QJL: concat signs along T-axis too. Empty stays empty.
            use_qjl_ ? mx::concatenate({keys_->signs, qk.signs}, 2) : keys_->signs,
        };
        QTuple v{
            mx::concatenate({values_->codes,  qv.codes},  2),
            mx::concatenate({values_->scales, qv.scales}, 2),
            use_qjl_ ? mx::concatenate({values_->signs, qv.signs}, 2) : values_->signs,
        };
        keys_ = std::move(k);
        values_ = std::move(v);
    } else {
        keys_ = std::move(qk);
        values_ = std::move(qv);
    }

    offset_ += new_keys.shape(2);
    return {turboquant_dequantize_kv(keys_.value(), group_size_, bits_),
            turboquant_dequantize_kv(values_.value(), group_size_, bits_)};
}

// --- KVQuantPolicy parsing ---

KVQuantPolicy parse_kv_quant_policy(const std::string& s) {
    if (s == "uniform")    return KVQuantPolicy::uniform;
    if (s == "turboquant") return KVQuantPolicy::turboquant;
    if (s == "hadamard")   return KVQuantPolicy::hadamard;
    if (s == "q8kv")       return KVQuantPolicy::q8kv;
    throw std::invalid_argument(
        "Unknown --cache-quant-policy '" + s +
        "' (expected: uniform, turboquant, hadamard, q8kv)");
}

const char* kv_quant_policy_name(KVQuantPolicy p) {
    switch (p) {
        case KVQuantPolicy::uniform:    return "uniform";
        case KVQuantPolicy::turboquant: return "turboquant";
        case KVQuantPolicy::hadamard:   return "hadamard";
        case KVQuantPolicy::q8kv:       return "q8kv";
    }
    return "?";
}

void maybe_quantize_kv_cache(
    std::vector<KVCache>& cache,
    std::optional<float> kv_bits,
    int kv_group_size,
    int quantized_kv_start,
    KVQuantPolicy policy)
{
    if (!kv_bits.has_value()) return;
    if (cache.empty()) return;
    if (cache[0].is_quantized()) return;
    if (cache[0].offset() <= quantized_kv_start) return;

    float bits_f = kv_bits.value();

    switch (policy) {
        case KVQuantPolicy::uniform: {
            // mx::quantize takes integer bits — round to nearest whole bit
            // and warn once if a fractional value was requested.
            int bits = static_cast<int>(std::lround(bits_f));
            if (std::fabs(bits_f - static_cast<float>(bits)) > 1e-6f) {
                static bool warned = false;
                if (!warned) {
                    std::cerr << "[kv-cache] uniform policy ignores fractional --kv-bits "
                              << bits_f << ", rounding to " << bits << "\n";
                    warned = true;
                }
            }
            for (size_t i = 0; i < cache.size(); i++) {
                auto& c = cache[i];
                if (!c.is_quantized() && c.offset() > 0) {
                    auto st = c.state();
                    if (st.size() == 2) {
                        QuantizedKVCache qc(kv_group_size, bits);
                        qc.update(st[0], st[1]);
                        cache[i] = KVCache(std::move(qc));
                    }
                }
            }
            return;
        }
        case KVQuantPolicy::turboquant: {
            // I5: Walsh-Hadamard rotate + PolarQuant (Gaussian-CDF-matched
            // non-uniform codebook) ± QJL 1-bit residual correction. Uses
            // TurboQuantKVCache; QJL is off by default (vanilla TurboQuant
            // already beats affine; the 1-bit correction is an optional
            // refinement controlled by the ctor flag, not yet plumbed
            // through the cmdline).
            int bits = static_cast<int>(std::lround(bits_f));
            if (bits < 1 || bits > 8) {
                throw std::invalid_argument(
                    "turboquant policy requires --kv-bits in [1,8], got " +
                    std::to_string(bits_f));
            }
            if (std::fabs(bits_f - static_cast<float>(bits)) > 1e-6f) {
                // PolarQuant codebook has 2^bits levels — fractional bpw
                // (e.g. 3.5) needs per-group bit-width selection; not yet
                // implemented, round to nearest int.
                static bool warned_tq = false;
                if (!warned_tq) {
                    std::cerr << "[kv-cache] turboquant policy ignores fractional --kv-bits "
                              << bits_f << ", rounding to " << bits << "\n";
                    warned_tq = true;
                }
            }
            for (size_t i = 0; i < cache.size(); i++) {
                auto& c = cache[i];
                if (!c.is_quantized() && c.offset() > 0) {
                    auto st = c.state();
                    if (st.size() == 2) {
                        TurboQuantKVCache tc(kv_group_size, bits, /*use_qjl=*/false);
                        tc.update(st[0], st[1]);
                        cache[i] = KVCache(std::move(tc));
                    }
                }
            }
            return;
        }
        case KVQuantPolicy::hadamard: {
            // I9: Walsh-Hadamard pre-rotation + affine quant. Rotation along
            // head_dim decorrelates channels before quantize; the saved tuple
            // holds the rotated quantized weights, and reads inverse-rotate
            // after dequant. See HadamardKVCache.
            int bits = static_cast<int>(std::lround(bits_f));
            if (std::fabs(bits_f - static_cast<float>(bits)) > 1e-6f) {
                static bool warned_h = false;
                if (!warned_h) {
                    std::cerr << "[kv-cache] hadamard policy ignores fractional --kv-bits "
                              << bits_f << ", rounding to " << bits << "\n";
                    warned_h = true;
                }
            }
            for (size_t i = 0; i < cache.size(); i++) {
                auto& c = cache[i];
                if (!c.is_quantized() && c.offset() > 0) {
                    auto st = c.state();
                    if (st.size() == 2) {
                        HadamardKVCache hc(kv_group_size, bits);
                        hc.update(st[0], st[1]);
                        cache[i] = KVCache(std::move(hc));
                    }
                }
            }
            return;
        }
        case KVQuantPolicy::q8kv:
            // TODO(I8): row-major Q8 KV layout (port from ik_llama.cpp).
            throw std::runtime_error(
                "q8kv policy not yet implemented; "
                "--cache-quant-policy=uniform for now");
    }
}

} // namespace mlx_lm
