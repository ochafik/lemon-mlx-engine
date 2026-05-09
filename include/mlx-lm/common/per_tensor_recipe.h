// Copyright © 2025 Apple Inc. — Ported to C++
// Per-tensor mixed-bit quantization recipe loader.
//
// Mirrors ik_llama.cpp's `--custom-q regex=type` (examples/quantize/quantize.cpp:167)
// and unsloth UD-MLX-4bit's per-tensor recipe pattern. Lets a user request
// e.g. `--per-tensor-quant '.*ffn.*=mxfp4'` to drop FFN tensors to MXFP4
// while leaving attention at the checkpoint default.
//
// Each entry is a (regex, partial override) pair. Fields left empty fall
// back to whatever the checkpoint config.json declared for that layer
// (default_quantization or per_layer override).
#pragma once

#include <mlx-lm/common/base_config.h>
#include <optional>
#include <regex>
#include <string>
#include <vector>

namespace mlx_lm {

struct PerTensorOverride {
    std::regex pattern;
    std::string pattern_src;          // human-readable form (for errors / logging)
    std::optional<QuantizationMode> mode;
    std::optional<int> bits;
    std::optional<int> group_size;
};

struct PerTensorRecipe {
    std::vector<PerTensorOverride> entries;
    bool empty() const { return entries.empty(); }
};

// Parse a single CLI spec of the form:
//
//   <regex>=<mode>[:bits[:group_size]]
//
// where <mode> is one of: affine | mxfp4 | mxfp8 | nvfp4. To skip the mode
// (i.e. only override bits/group_size) use the placeholder `-`, e.g.
// `.*q_proj=-:6:32` to override bits and group_size only.
//
// Examples:
//   ".*ffn.*=mxfp4"                        -> mxfp4, bits/group from default
//   ".*self_attn\\.q_proj=affine:6:32"     -> affine, b=6, g=32
//   ".*\\.experts\\..*=mxfp4:4:32"         -> mxfp4 b=4 g=32 for all experts
//   ".*lm_head=-:8"                        -> bits=8, mode/group unchanged
//
// Throws std::invalid_argument on malformed input.
PerTensorOverride parse_per_tensor_override(const std::string& spec);

// Apply a recipe to a PerLayerQuantization map. For each prefix in the
// model, if any recipe entry matches (in declaration order, last match
// wins, mirroring ik_llama's `--custom-q`), the override fields are
// merged into a per-layer entry on top of the existing default/per-layer
// values. Layers not matched by any entry are untouched.
//
// `tensor_prefixes` is the set of tensor prefixes that have associated
// quantized weights (i.e. `<prefix>.scales` exists). The recipe only
// applies if a prefix matches at least one regex.
void apply_per_tensor_recipe(
    PerLayerQuantization& plq,
    const PerTensorRecipe& recipe,
    const std::vector<std::string>& tensor_prefixes);

} // namespace mlx_lm
