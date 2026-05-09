// Copyright © 2025 Apple Inc. — Ported to C++

#include <mlx-lm/common/per_tensor_recipe.h>
#include <stdexcept>

namespace mlx_lm {

namespace {
// Split "regex=mode[:bits[:group]]" on the *last* '='. We use the last
// occurrence so regexes that legitimately contain '=' (e.g. negative
// lookaheads with `(?=...)`) round-trip correctly.
std::pair<std::string, std::string>
split_on_last_eq(const std::string& spec) {
    auto pos = spec.rfind('=');
    if (pos == std::string::npos) {
        throw std::invalid_argument(
            "--per-tensor-quant: missing '=' between pattern and override "
            "(got: '" + spec + "')");
    }
    return {spec.substr(0, pos), spec.substr(pos + 1)};
}

// Split the override RHS on ':' — at most 3 parts (mode, bits, group_size).
std::vector<std::string> split_colons(const std::string& rhs) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= rhs.size()) {
        auto pos = rhs.find(':', start);
        if (pos == std::string::npos) {
            out.push_back(rhs.substr(start));
            break;
        }
        out.push_back(rhs.substr(start, pos - start));
        start = pos + 1;
    }
    return out;
}
} // namespace

PerTensorOverride parse_per_tensor_override(const std::string& spec) {
    auto [pattern_src, rhs] = split_on_last_eq(spec);
    if (pattern_src.empty()) {
        throw std::invalid_argument(
            "--per-tensor-quant: empty pattern in '" + spec + "'");
    }
    if (rhs.empty()) {
        throw std::invalid_argument(
            "--per-tensor-quant: empty override in '" + spec + "'");
    }

    PerTensorOverride ov;
    ov.pattern_src = pattern_src;
    try {
        ov.pattern = std::regex(pattern_src);
    } catch (const std::regex_error& e) {
        throw std::invalid_argument(
            "--per-tensor-quant: invalid regex '" + pattern_src +
            "': " + e.what());
    }

    auto parts = split_colons(rhs);
    // parts[0] = mode (or "-" for unchanged)
    // parts[1] = bits (optional, "-" for unchanged)
    // parts[2] = group_size (optional, "-" for unchanged)
    if (parts.size() > 3) {
        throw std::invalid_argument(
            "--per-tensor-quant: too many ':' separators in '" + rhs +
            "' (max: mode:bits:group_size)");
    }

    if (!parts[0].empty() && parts[0] != "-") {
        ov.mode = parse_quantization_mode(parts[0]);
    }
    if (parts.size() >= 2 && !parts[1].empty() && parts[1] != "-") {
        try {
            ov.bits = std::stoi(parts[1]);
        } catch (...) {
            throw std::invalid_argument(
                "--per-tensor-quant: bits must be an integer (got '" +
                parts[1] + "')");
        }
    }
    if (parts.size() >= 3 && !parts[2].empty() && parts[2] != "-") {
        try {
            ov.group_size = std::stoi(parts[2]);
        } catch (...) {
            throw std::invalid_argument(
                "--per-tensor-quant: group_size must be an integer (got '" +
                parts[2] + "')");
        }
    }

    return ov;
}

void apply_per_tensor_recipe(
    PerLayerQuantization& plq,
    const PerTensorRecipe& recipe,
    const std::vector<std::string>& tensor_prefixes)
{
    if (recipe.empty()) return;

    // Resolve the base quant for a prefix: existing per-layer, else default.
    auto resolve_base = [&](const std::string& prefix) -> std::optional<Quantization> {
        auto it = plq.per_layer.find(prefix);
        if (it != plq.per_layer.end()) {
            if (it->second.tag == QuantizationOptionTag::Skip) {
                // Skipped layers stay skipped; recipe doesn't un-skip.
                return std::nullopt;
            }
            return it->second.quantization;
        }
        return plq.default_quantization;
    };

    for (const auto& prefix : tensor_prefixes) {
        // Last match wins (mirrors ik_llama --custom-q).
        const PerTensorOverride* matched = nullptr;
        for (const auto& ov : recipe.entries) {
            if (std::regex_search(prefix, ov.pattern)) {
                matched = &ov;
            }
        }
        if (!matched) continue;

        auto base = resolve_base(prefix);
        if (!base.has_value()) continue;  // skipped layer

        Quantization merged = *base;
        if (matched->mode.has_value())       merged.mode       = *matched->mode;
        if (matched->bits.has_value())       merged.bits       = *matched->bits;
        if (matched->group_size.has_value()) merged.group_size = *matched->group_size;

        plq.per_layer[prefix] = QuantizationOption::quantize(merged);
    }
}

} // namespace mlx_lm
