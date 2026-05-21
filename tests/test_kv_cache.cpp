// Tests for KV cache

#include <catch2/catch_test_macros.hpp>
#include <mlx-lm/common/generate_params.h>
#include <mlx-lm/common/kv_cache.h>
#include <mlx/mlx.h>

#include <stdexcept>
#include <string>

TEST_CASE("KVCacheSimple basic update", "[kvcache]") {
    mlx_lm::KVCacheSimple cache;
    REQUIRE(cache.offset() == 0);
    REQUIRE(!cache.max_size().has_value());

    auto keys = mlx::core::ones({1, 4, 3, 64});   // [B, heads, seq, dim]
    auto values = mlx::core::ones({1, 4, 3, 64});

    auto [k, v] = cache.update(keys, values);
    REQUIRE(cache.offset() == 3);
    REQUIRE(k.shape(2) == 3);
}

TEST_CASE("KVCacheSimple accumulates", "[kvcache]") {
    mlx_lm::KVCacheSimple cache;

    auto k1 = mlx::core::ones({1, 4, 5, 64});
    auto v1 = mlx::core::ones({1, 4, 5, 64});
    cache.update(k1, v1);
    REQUIRE(cache.offset() == 5);

    auto k2 = mlx::core::ones({1, 4, 3, 64});
    auto v2 = mlx::core::ones({1, 4, 3, 64});
    auto [k, v] = cache.update(k2, v2);
    REQUIRE(cache.offset() == 8);
    REQUIRE(k.shape(2) == 8);
}

TEST_CASE("KVCacheSimple trim", "[kvcache]") {
    mlx_lm::KVCacheSimple cache;

    auto keys = mlx::core::ones({1, 4, 10, 64});
    auto values = mlx::core::ones({1, 4, 10, 64});
    cache.update(keys, values);

    int trimmed = cache.trim(3);
    REQUIRE(trimmed == 3);
    REQUIRE(cache.offset() == 7);
}

TEST_CASE("RotatingKVCache basic", "[kvcache]") {
    mlx_lm::RotatingKVCache cache(16, 4);
    REQUIRE(cache.offset() == 0);
    REQUIRE(cache.max_size().value() == 16);
}

TEST_CASE("Type-erased KVCache", "[kvcache]") {
    mlx_lm::KVCache cache; // defaults to KVCacheSimple
    REQUIRE(cache.offset() == 0);
    REQUIRE(!cache.max_size().has_value());
    REQUIRE(cache.is_trimmable());
}

TEST_CASE("create_causal_mask", "[kvcache]") {
    auto mask = mlx_lm::create_causal_mask(4, 0);
    REQUIRE(mask.shape(0) == 4);
    REQUIRE(mask.shape(1) == 4);
}

// ---- KVQuantPolicy cmdline routing (I4 scaffold) ----

TEST_CASE("parse_kv_quant_policy known values", "[kvcache][policy]") {
    using mlx_lm::KVQuantPolicy;
    using mlx_lm::parse_kv_quant_policy;
    REQUIRE(parse_kv_quant_policy("uniform")    == KVQuantPolicy::uniform);
    REQUIRE(parse_kv_quant_policy("turboquant") == KVQuantPolicy::turboquant);
    REQUIRE(parse_kv_quant_policy("hadamard")   == KVQuantPolicy::hadamard);
    REQUIRE(parse_kv_quant_policy("q8kv")       == KVQuantPolicy::q8kv);
}

TEST_CASE("parse_kv_quant_policy rejects unknown", "[kvcache][policy]") {
    REQUIRE_THROWS_AS(
        mlx_lm::parse_kv_quant_policy("affine"),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        mlx_lm::parse_kv_quant_policy(""),
        std::invalid_argument);
}

TEST_CASE("kv_quant_policy_name round-trip", "[kvcache][policy]") {
    using mlx_lm::KVQuantPolicy;
    using mlx_lm::kv_quant_policy_name;
    using mlx_lm::parse_kv_quant_policy;
    for (auto p : {KVQuantPolicy::uniform, KVQuantPolicy::turboquant,
                   KVQuantPolicy::hadamard, KVQuantPolicy::q8kv}) {
        std::string name = kv_quant_policy_name(p);
        REQUIRE(parse_kv_quant_policy(name) == p);
    }
}

TEST_CASE("GenerateParameters fractional kv_bits round-trip", "[kvcache][policy]") {
    mlx_lm::GenerateParameters params;
    REQUIRE(!params.kv_bits.has_value());
    REQUIRE(params.kv_quant_policy == mlx_lm::KVQuantPolicy::uniform);

    params.kv_bits = 3.5f;
    params.kv_quant_policy = mlx_lm::parse_kv_quant_policy("turboquant");
    REQUIRE(params.kv_bits.has_value());
    REQUIRE(params.kv_bits.value() == 3.5f);
    REQUIRE(params.kv_quant_policy == mlx_lm::KVQuantPolicy::turboquant);
}

TEST_CASE("maybe_quantize_kv_cache routes stub policies to throw", "[kvcache][policy]") {
    using mlx_lm::KVCache;
    using mlx_lm::KVCacheSimple;
    using mlx_lm::KVQuantPolicy;

    // Build a populated cache so the routing function actually reaches the
    // policy switch (it returns early for empty / zero-offset caches).
    auto k = mlx::core::ones({1, 4, 3, 64});
    auto v = mlx::core::ones({1, 4, 3, 64});

    auto build_cache = [&]() {
        std::vector<KVCache> cache;
        KVCacheSimple s;
        s.update(k, v);
        cache.emplace_back(std::move(s));
        return cache;
    };

    SECTION("turboquant throws not-implemented") {
        auto cache = build_cache();
        REQUIRE_THROWS_AS(
            mlx_lm::maybe_quantize_kv_cache(cache, 3.5f, 64, 0,
                                            KVQuantPolicy::turboquant),
            std::runtime_error);
    }
    SECTION("hadamard throws not-implemented") {
        auto cache = build_cache();
        REQUIRE_THROWS_AS(
            mlx_lm::maybe_quantize_kv_cache(cache, 4.0f, 64, 0,
                                            KVQuantPolicy::hadamard),
            std::runtime_error);
    }
    SECTION("q8kv path runs and quantizes the cache") {
        auto cache = build_cache();
        // Q8_KV is now implemented (I8). Should swap to KVCacheQ8KV and
        // report is_quantized() == true.
        mlx_lm::maybe_quantize_kv_cache(cache, 8.0f, 64, 0,
                                        KVQuantPolicy::q8kv);
        REQUIRE(cache[0].is_quantized());
    }
    SECTION("uniform path runs and quantizes the cache") {
        auto cache = build_cache();
        // Should not throw; should swap to a QuantizedKVCache.
        mlx_lm::maybe_quantize_kv_cache(cache, 4.0f, 64, 0,
                                        KVQuantPolicy::uniform);
        REQUIRE(cache[0].is_quantized());
    }
    SECTION("uniform path tolerates fractional kv_bits (rounds to int)") {
        auto cache = build_cache();
        mlx_lm::maybe_quantize_kv_cache(cache, 3.6f, 64, 0,
                                        KVQuantPolicy::uniform);
        REQUIRE(cache[0].is_quantized());
    }
    SECTION("nullopt kv_bits is a no-op for any policy") {
        auto cache = build_cache();
        mlx_lm::maybe_quantize_kv_cache(cache, std::nullopt, 64, 0,
                                        KVQuantPolicy::turboquant);
        REQUIRE(!cache[0].is_quantized());
    }
}

// ---- Q8_KV row-major cache (I8) ----
//
// These tests exercise the new KVCacheQ8KV class directly: round-trip MSE on
// a small random fp16 K tensor, and the cosine similarity between the fp16
// reference `q @ K^T` and the int8 `dot_qk(q, K)`.

namespace {

namespace mx = mlx::core;

// Mean squared error between two same-shape fp32 tensors (scalar fp32).
mx::array tensor_mse(const mx::array& a, const mx::array& b) {
    auto diff = mx::subtract(a, b);
    return mx::mean(mx::multiply(diff, diff));
}

// Cosine similarity between two flattened fp32 vectors (scalar fp32).
mx::array cosine_sim(const mx::array& a, const mx::array& b) {
    auto af = mx::reshape(mx::astype(a, mx::float32), {-1});
    auto bf = mx::reshape(mx::astype(b, mx::float32), {-1});
    auto dot = mx::sum(mx::multiply(af, bf));
    auto na  = mx::sqrt(mx::sum(mx::multiply(af, af)));
    auto nb  = mx::sqrt(mx::sum(mx::multiply(bf, bf)));
    auto eps = mx::array(1e-12f, mx::float32);
    return mx::divide(dot, mx::maximum(mx::multiply(na, nb), eps));
}

}  // namespace

TEST_CASE("KVCacheQ8KV round-trip MSE under 1e-3", "[kvcache][q8kv]") {
    // Shape from the task spec: B=1, H=4, T=8, D=64.
    const int B = 1, H = 4, T = 8, D = 64;
    mx::random::seed(7);
    auto k_fp16 = mx::astype(mx::random::normal({B, H, T, D}), mx::float16);

    auto qt = mlx_lm::KVCacheQ8KV::quantize(k_fp16);

    // Storage shapes & dtypes — confirm the row-major layout we promised.
    REQUIRE(qt.weight.dtype() == mx::int8);
    REQUIRE(qt.scales.dtype() == mx::float16);
    REQUIRE(qt.weight.shape() == mx::Shape{B, H, T, D});
    REQUIRE(qt.scales.shape() == mx::Shape{B, H, T, 1});

    auto deq = mlx_lm::KVCacheQ8KV::dequantize(qt, mx::float32);
    auto ref_f32 = mx::astype(k_fp16, mx::float32);

    auto mse = tensor_mse(ref_f32, deq);
    mx::eval(mse);
    float mse_v = mse.item<float>();
    INFO("Q8_KV round-trip MSE = " << mse_v);
    REQUIRE(mse_v < 1e-3f);
}

TEST_CASE("KVCacheQ8KV dot product cosine ≥ 0.99", "[kvcache][q8kv]") {
    const int B = 1, H = 4, M = 1, T = 8, D = 64;
    mx::random::seed(11);
    auto k_fp16 = mx::astype(mx::random::normal({B, H, T, D}), mx::float16);
    auto q_fp16 = mx::astype(mx::random::normal({B, H, M, D}), mx::float16);

    // Reference: full-precision q @ K^T computed in fp32.
    auto k_f32 = mx::astype(k_fp16, mx::float32);
    auto q_f32 = mx::astype(q_fp16, mx::float32);
    auto ref = mx::matmul(q_f32, mx::swapaxes(k_f32, -2, -1)); // [B,H,M,T]

    // Q8_KV path.
    auto qt = mlx_lm::KVCacheQ8KV::quantize(k_fp16);
    auto got = mlx_lm::KVCacheQ8KV::dot_qk(q_fp16, qt);       // [B,H,M,T]

    auto cs = cosine_sim(ref, mx::astype(got, mx::float32));
    mx::eval(cs);
    float cs_v = cs.item<float>();
    INFO("Q8_KV dot_qk cosine = " << cs_v);
    REQUIRE(cs_v >= 0.99f);
}

TEST_CASE("KVCacheQ8KV update appends and stays quantized", "[kvcache][q8kv]") {
    // End-to-end smoke test of update_impl + concatenation along T.
    mlx_lm::KVCacheQ8KV cache;
    REQUIRE(cache.offset() == 0);

    mx::random::seed(13);
    auto k1 = mx::astype(mx::random::normal({1, 4, 3, 64}), mx::float16);
    auto v1 = mx::astype(mx::random::normal({1, 4, 3, 64}), mx::float16);

    auto [k_out, v_out] = cache.update(k1, v1);
    REQUIRE(cache.offset() == 3);
    REQUIRE(k_out.shape(2) == 3);
    REQUIRE(cache.raw_keys().has_value());
    REQUIRE(cache.raw_keys()->weight.dtype() == mx::int8);

    auto k2 = mx::astype(mx::random::normal({1, 4, 2, 64}), mx::float16);
    auto v2 = mx::astype(mx::random::normal({1, 4, 2, 64}), mx::float16);
    auto [k_out2, v_out2] = cache.update(k2, v2);
    REQUIRE(cache.offset() == 5);
    REQUIRE(k_out2.shape(2) == 5);
    REQUIRE(cache.raw_keys()->weight.shape(2) == 5);

    // Type-erased wrapper recognises it as quantized.
    mlx_lm::KVCache erased(std::move(cache));
    REQUIRE(erased.is_quantized());
    REQUIRE(erased.offset() == 5);
}
