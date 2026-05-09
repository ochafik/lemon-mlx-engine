// Copyright © 2025 Apple Inc. — Ported to C++
#pragma once

#include <nlohmann/json.hpp>
#include <cctype>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <variant>

namespace mlx_lm {

// Quantization mode. Names match MLX core's `mode` string in
// quantized_matmul / quantize / dequantize / gather_qmm.
//   - Affine: standard MLX uint32-packed weights with per-group scales (+ biases).
//   - Mxfp4 : OCP MX FP4 (g=32, b=4), used by gpt-oss class checkpoints.
//   - Mxfp8 : OCP MX FP8 (g=32, b=8), activation-quant required at runtime.
//   - Nvfp4 : NVIDIA NVFP4 (g=16, b=4), Blackwell-class with activation-quant.
enum class QuantizationMode {
    Affine,
    Mxfp4,
    Mxfp8,
    Nvfp4,
};

// Stringify a QuantizationMode for MLX core ops (which take the mode as a
// string keyword: "affine" | "mxfp4" | "mxfp8" | "nvfp4").
inline const char* to_mlx_mode_string(QuantizationMode mode) {
    switch (mode) {
        case QuantizationMode::Affine: return "affine";
        case QuantizationMode::Mxfp4:  return "mxfp4";
        case QuantizationMode::Mxfp8:  return "mxfp8";
        case QuantizationMode::Nvfp4:  return "nvfp4";
    }
    return "affine";
}

// Parse a mode string (case-insensitive). Throws on unknown modes so
// checkpoints with novel modes fail loudly rather than silently degrading.
inline QuantizationMode parse_quantization_mode(const std::string& s) {
    // lowercase compare
    std::string lower;
    lower.reserve(s.size());
    for (char c : s) lower.push_back(static_cast<char>(std::tolower(c)));
    if (lower == "affine") return QuantizationMode::Affine;
    if (lower == "mxfp4")  return QuantizationMode::Mxfp4;
    if (lower == "mxfp8")  return QuantizationMode::Mxfp8;
    if (lower == "nvfp4")  return QuantizationMode::Nvfp4;
    throw std::invalid_argument(
        "Unknown quantization mode: '" + s + "' "
        "(expected one of: affine, mxfp4, mxfp8, nvfp4)");
}

// Quantization parameters.
struct Quantization {
    int group_size = 64;
    int bits = 4;
    QuantizationMode mode = QuantizationMode::Affine;
};

inline void from_json(const nlohmann::json& j, Quantization& q) {
    q.group_size = j.value("group_size", 64);
    q.bits = j.value("bits", 4);
    auto mode_str = j.value("mode", std::string("affine"));
    q.mode = parse_quantization_mode(mode_str);
}

// Per-layer quantization option.
enum class QuantizationOptionTag { Skip, Quantize };

struct QuantizationOption {
    QuantizationOptionTag tag;
    Quantization quantization; // only valid if tag == Quantize

    static QuantizationOption skip() { return {QuantizationOptionTag::Skip, {}}; }
    static QuantizationOption quantize(Quantization q) { return {QuantizationOptionTag::Quantize, q}; }
};

// Per-layer quantization map with optional default.
struct PerLayerQuantization {
    std::optional<Quantization> default_quantization;
    std::unordered_map<std::string, QuantizationOption> per_layer;

    std::optional<Quantization> quantization_for(const std::string& layer) const {
        auto it = per_layer.find(layer);
        if (it != per_layer.end()) {
            if (it->second.tag == QuantizationOptionTag::Skip) return std::nullopt;
            return it->second.quantization;
        }
        return default_quantization;
    }
};

// EOS token ID can be a single int or array of ints.
struct IntOrIntArray {
    std::vector<int> values;
};

inline void from_json(const nlohmann::json& j, IntOrIntArray& v) {
    if (j.is_number()) {
        v.values = {j.get<int>()};
    } else if (j.is_array()) {
        v.values = j.get<std::vector<int>>();
    }
}

// Base configuration read from config.json.
struct BaseConfiguration {
    std::string model_type;
    std::optional<PerLayerQuantization> per_layer_quantization;
    std::optional<IntOrIntArray> eos_token_ids;
};

// Parse BaseConfiguration from JSON.
BaseConfiguration parse_base_configuration(const nlohmann::json& config);

} // namespace mlx_lm
