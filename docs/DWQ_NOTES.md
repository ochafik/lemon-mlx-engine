# DWQ (Dynamic Weight Quantization) — load path

DWQ checkpoints from `mlx-community` use the same on-disk layout as a plain
MLX-affine quantized model: each linear weight stored as packed uint32
`<prefix>.weight` plus `<prefix>.scales` and `<prefix>.biases` (the DWQ
distillation only updates the scales/biases values — the layout is
unchanged). `config.json["quantization"]` likewise looks identical
(`{"group_size": 64, "bits": 4}`, no `mode` field).

## Smoke test

Confirmed at `feat/quant-mode-mxfp4-nvfp4` (HEAD post-I1, commit `78dc3f1`):

```
echo "hi" | ./build/chat mlx-community/Qwen3-0.6B-4bit-DWQ \
    --max-tokens 1 --temperature 0.0
```

Output (truncated):
```
Loading model: mlx-community/Qwen3-0.6B-4bit-DWQ
Model loaded. Memory: active=533 MB, peak=645 MB, cache=112 MB
Assistant: <think>
Prompt:     9 tokens, 44.751 tokens/s, 0.201113s
Generation: 1 tokens, 27.9055 tokens/s, 0.0358352s
```

Model loads through the existing `register_quantized_weights` path
(`src/common/quantize_utils.cpp`) — the structural sniffer picks up
`<prefix>.scales` siblings and registers them with mode `affine`
(default), which is correct for DWQ.

## What is *not* covered

DWQ models that ship at sub-4 bits (e.g. `*-3bit-DWQ`) likely still load
because the layout is the same, but a numerical eyeball / perplexity
check is out of scope here. Larger DWQ MoE checkpoints
(`Qwen3-30B-A3B-4bit-DWQ`) reuse `gather_qmm` via `SwitchLinear`, which
also goes through the same registry — but smoke testing the 30B model
exceeds this prototype's resource budget.
