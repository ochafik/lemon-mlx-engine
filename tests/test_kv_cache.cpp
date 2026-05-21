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
