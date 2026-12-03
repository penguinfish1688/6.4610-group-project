# Qwen3-Omni vision encoder

`modeling_qwen3_omni.py` contains the actual editable vision tower extracted from
Transformers **5.13.0**, matching D2's dependency pin. This includes patch
embedding, position embeddings, attention, MLPs, spatial merging, and DeepStack
features. Its configuration class and generic model utilities come from the
pinned Transformers installation. Provenance and extraction changes are in
[UPSTREAM.json](UPSTREAM.json); the original [Apache-2.0 license](LICENSE) is retained.

The encoder starts with the native forward computation and parameter names. It
is not yet a streaming student, token compressor, or distillation trainer.
Modify this file for Stage I; keep the installed upstream implementation as the
teacher/reference. Small CPU tests compare forward outputs and gradients with
the upstream tower, including DeepStack outputs and eager/SDPA attention.

## Released architecture

See the [specification table and architecture walkthrough](../../README.md#official-qwen3-omni-vision-encoder).
The diagram shows the native encoder, including the three DeepStack connections
to the Thinker; those connections still need to be integrated into D2.

![Native Qwen3-Omni vision encoder](../../docs/assets/qwen3_omni_vision_encoder.png)

The checked-in [config.json](config.json) is extracted from the official
`Qwen/Qwen3-Omni-30B-A3B-Instruct` checkpoint at revision
`26291f793822fb6be9555850f06dfe95f2d7e695`. It includes **27 blocks, width 1152,
16 attention heads, MLP width 4304, 16 × 16 spatial patches, temporal patch
size 2, and 2 × 2 spatial merging to width 2048**. DeepStack taps zero-based
blocks `[8, 16, 24]`. The 2,304 learned position embeddings are the pinned
implementation's default, made explicit in our extracted config.

To inspect the architecture without downloading weights or allocating its
538,631,408 parameters in CPU/GPU memory, run from the repository root:

```python
import torch
from model.vision_encoder import Qwen3OmniMoeVisionEncoder, Qwen3OmniMoeVisionEncoderConfig

config = Qwen3OmniMoeVisionEncoderConfig.from_pretrained("model/vision_encoder")
with torch.device("meta"):
    encoder = Qwen3OmniMoeVisionEncoder(config)
print(sum(p.numel() for p in encoder.parameters()))  # 538631408
```

This constructs an architecture for inspection, not pretrained weights. Use this
config instead of a bare `Qwen3OmniMoeVisionEncoderConfig()`: the generic class
defaults to output width 3584, whereas this released checkpoint uses **2048**.

For processor grid `(T, H, W)`, the flattened input is `[T*H*W, 1536]`;
`last_hidden_state` is `[T*H*W, 1152]`; `pooler_output` and each of the three
`deepstack_features` are `[T*H*W/4, 2048]`. Here `T` counts **two-frame groups**,
and `H, W` count 16-pixel patches, not raw pixels. Packed samples concatenate
these token axes. Spatial dimensions must be divisible by the merge size.

Each transformer block performs `x += attention(LayerNorm(x))`, followed by
`x += MLP(LayerNorm(x))`. Attention is bidirectional over the spatial grid of
one temporal group, with separate attention segments for other groups/samples.
The main merger normalizes width-1152 tokens before grouping; each DeepStack
merger groups first and normalizes width-4608 vectors. All four mergers use
`4608 → GELU → 2048` projections with an initial `4608 → 4608` linear layer.

## Load pretrained vision weights

Given a local snapshot of `Qwen/Qwen3-Omni-30B-A3B-Instruct`, export only the
`thinker.visual.*` tensors. The D2 release identifies its backbone revision as
`26291f793822fb6be9555850f06dfe95f2d7e695`.

```bash
python scripts/export_vision_encoder.py \
  --checkpoint /path/to/Qwen3-Omni-30B-A3B-Instruct \
  --output checkpoints/vision_encoder
```

Run this from the repository root after installing dependencies. It reads local
safetensors files on CPU without constructing the language or speech model.
Use a new or empty output directory. No pretrained weights are included in Git.

```python
import torch
from model.vision_encoder import Qwen3OmniMoeVisionEncoder

encoder = Qwen3OmniMoeVisionEncoder.from_pretrained(
    "checkpoints/vision_encoder",
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
).to("cuda").eval()

# Use the matching Qwen3-Omni processor to prepare flattened pixel patches
# and image_grid_thw / video_grid_thw. These are not raw RGB image tensors.
with torch.inference_mode():
    features = encoder(
        hidden_states=pixel_values.to("cuda", dtype=torch.bfloat16),
        grid_thw=grid_thw.to("cuda"),
    )
# features.pooler_output: merged tokens in the Thinker's embedding dimension.
# features.deepstack_features: additional features injected at intermediate layers.
```

`pixel_values` and `grid_thw` above are processor outputs supplied by the caller;
this is the encoder call pattern, not a complete video-loading script. The
processor's image/video ordering and temporal grouping must be preserved.

The checkpoint's processor uses RGB mean/std `[0.5, 0.5, 0.5]`, patch size 16,
temporal patch size 2, and merge size 2, as recorded in the
[official preprocessing config](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct/blob/26291f793822fb6be9555850f06dfe95f2d7e695/preprocessor_config.json).
Use the matching processor rather than manually flattening pixels.

## First experiments

1. Profile preprocessing, encoder latency, tokens per frame, and memory on ORCD.
2. Check incremental image processing before changing attention or distilling.
3. Specify when a temporal patch becomes available: every source frame in it
   must have arrived. Do not timestamp a two-frame patch at its first frame.
4. Compare spatial pooling or learned compression at several token budgets.
5. Decide how to preserve or adapt DeepStack features as well as the final merger.
6. Distill a student only after establishing the native encoder/compression baseline.

Tests use tiny random models and do not establish pretrained accuracy or GPU
latency. The [architecture notes](../../docs/architecture.md) describe the
four-stream D2 integration.
See the [D2-Omni adaptation plan](../../docs/architecture.md#vision-adaptation-plan)
for the proposed first experiment and training progression.
