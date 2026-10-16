# D2-Omni

NLP group project: extend [Dialogue-to-Duplex (D2)](https://github.com/penguinfish1688/D2-dialogue-to-duplex)
with streaming vision so an assistant can **see, listen, and speak simultaneously**.
We reuse Qwen3-Omni's pretrained visual understanding and D2's full-duplex speech
pipeline instead of training an omni model from scratch.

**Current status:** repository initialized, D2 source imported, and an editable
Qwen3-Omni vision encoder included. Streaming vision, distillation, audiovisual
training, and the webcam demo are research work still to implement.

## Repository layout

```text
data/
  stage1/                 Video preparation for vision distillation (CK)
  stage2/                 Synchronized audiovisual conversation preparation
  examples/               Small illustrative manifests, without media
model/
  backbone/               D2 source, tracked directly in this repository
    qwen3-omni-D2/         Main backbone to modify for vision integration
  vision_encoder/         Editable Qwen3-Omni vision tower and provenance
configs/                  Initial experiment design settings
scripts/                  Checkpoint preparation utilities
tests/                    Small CPU checks for the extracted vision encoder
evaluation/               Benchmark protocol and planned evaluation work
demo/                     Planned webcam/microphone/speech demo
docs/                     Architecture, task ownership, and progress updates
```

Dataset media, cached features, model weights, and run outputs are ignored by
Git. Put them in `data/raw/`, `data/processed/`, `data/features/`, `checkpoints/`,
or an external scratch/pool directory.

## Minimum viable result

1. A model supporting simultaneous audiovisual input and speech output.
2. Held-out AVQA results demonstrating use of visual information.
3. A short working webcam conversation demo.
4. Measured latency and comparable baseline results.

Start with one streaming video-QA example as a Stage II smoke test before
attempting longer conversations. GRPO is a stretch goal after the core system works.

## Approach

**Stage I — streaming vision and compression.** First profile the native visual
tower on incremental frames. If its cost is acceptable, prioritize token
compression and timeline alignment. Otherwise, distill a streaming student from
the frozen native encoder. Candidate video sources include AVQA training videos,
MSR-VTT, and ActivityNet Captions; QA labels are unnecessary for representation
distillation. One vision token per 80-ms interval (12.5 tokens/s) is an initial
budget to evaluate, not an established architecture or measured result.

**Stage II — audiovisual full-duplex SFT.** Add a visual lane alongside user audio
and delayed assistant audio. Build timestamped conversations from video QA,
synthesize speech where needed, and include interruptions, overlap, and silence.
Mix in audio-only D2 examples and ordinary AVQA training examples. Initialize
from Qwen3-Omni-D2, initially freeze the speech decoder, and investigate selective
updates or LoRA. Preserve causal access to media and D2's training/inference order.

The native audio clock is 80 ms; this does **not** guarantee 80-ms response
latency. Vision preprocessing, frame arrival, token count, model compute, and
audio playback all contribute to the measured delay.

See [architecture notes](docs/architecture.md), [data contracts](data/README.md),
and the [task board](docs/tasks.md).

## Setup

Use Python 3.12 and the dependencies pinned by the imported D2 revision. From
this directory:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -c model/backbone/qwen3-omni-D2/configs/requirements.txt -e './model/backbone[qwen]'
python -m pip install -c model/backbone/qwen3-omni-D2/configs/requirements.txt -e .
python -m unittest discover -s tests -v
```

The D2 runtime has additional GPU/driver and system dependency requirements; use
the imported [installation guide](model/backbone/README.md#installation) as the
source of truth. Run model inference and training on an allocated ORCD GPU, with
model/download caches on scratch or pool. Use `HF_HOME` to select the cache path.
Confirm current ORCD partitions, GPU limits, and storage quotas for your account
before planning runs; the project notes' quotas are planning assumptions.

To try the existing **audio-only** D2 baseline on a suitable GPU allocation:

```bash
d2-qwen app
```

This command may download the pretrained backbone and D2 weights. It does not
enable vision. Follow the backbone guide for remote port forwarding and inference.

For vision-only checkpoint extraction and a local encoder example, see
[model/vision_encoder](model/vision_encoder/README.md).

## Official Qwen3-Omni vision encoder

The editable official encoder is in
[`model/vision_encoder/modeling_qwen3_omni.py`](model/vision_encoder/modeling_qwen3_omni.py).
It is extracted from **Transformers 5.13.0**, the implementation used by this
project's D2 dependency pin; the [official Qwen3-Omni project](https://github.com/QwenLM/Qwen3-Omni)
uses Transformers for model code. The extraction preserves the vision forward
computation and weight names, with its Apache-2.0 license and
[provenance](model/vision_encoder/UPSTREAM.json).

The specifications below describe **Qwen/Qwen3-Omni-30B-A3B-Instruct**, revision
`26291f793822fb6be9555850f06dfe95f2d7e695`, matching D2's backbone. They come from
the [official checkpoint config](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct/blob/26291f793822fb6be9555850f06dfe95f2d7e695/config.json)
and [pinned implementation](https://github.com/huggingface/transformers/blob/v5.13.0/src/transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py).
A standalone [config.json](model/vision_encoder/config.json) is included;
pretrained weights are loaded separately using the encoder's export instructions.

| Component | Released encoder specification |
| --- | --- |
| Encoder type | Dense vision transformer (ViT); 27 blocks |
| Patch embedding | RGB Conv3d; kernel and stride `(2, 16, 16)` in time, height, width |
| Hidden width | 1,152 |
| Attention | 16 heads, 72 dimensions/head; full, noncausal spatial attention within each temporal group |
| Block MLP | `1152 → 4304 → 1152`, tanh-approximate GELU |
| Normalization | Pre-LayerNorm, epsilon `1e-6`, with two residual connections/block |
| Position information | Learned 48 × 48 spatial embedding grid (2,304 positions), bilinearly interpolated; 2D rotary positions in attention |
| Spatial merger | Concatenate 2 × 2 neighboring patches: `4608 → 4608 → 2048` with GELU |
| DeepStack | Three separate mergers after blocks **8, 16, 24** (zero-based); outputs added after Thinker layers **0, 1, 2** |
| Output | Main features plus three DeepStack feature tensors, each `[N/4, 2048]` |
| Parameters | **538,631,408** including the main merger and all three DeepStack mergers (~539M) |

`N` is the total number of patch tokens before spatial merging. The 48 × 48
position grid is interpolated to the processed resolution; it is not a fixed
input-size requirement. **The released output width is 2,048**; the generic
Transformers config constructor defaults to 3,584, so use the checkpoint config.

![Qwen3-Omni vision encoder architecture, including patch embedding, 27 transformer blocks, spatial merger, and three DeepStack branches](docs/assets/qwen3_omni_vision_encoder.png)

*Diagram drawn from the pinned source and checkpoint config. Regenerate with
`python scripts/draw_vision_encoder.py` after installing the optional `matplotlib` package.*

### How an image becomes visual tokens

1. **Prepare patches.** The processor resizes and normalizes the image/video,
   then groups pixels into 16 × 16 patches across two frames. A still image is
   repeated to fill that temporal pair. Each flattened RGB patch has 1,536 values;
   the Conv3d projects it into a 1,152-dimensional vector.
2. **Build visual features.** Add interpolated spatial embeddings, then run 27
   transformer blocks. Attention lets a patch use information from all spatial
   patches in its temporal group. The blocks preserve the patch count and width.
3. **Reduce the token count.** The final merger groups four neighboring vectors
   and projects their concatenation into one 2,048-dimensional visual token. For
   an image processed at 448 × 448, this is `28 × 28 = 784` patch tokens becoming
   **196 visual tokens**. These replace image/video placeholders at the Thinker input.
4. **Preserve intermediate detail.** DeepStack takes features from the 9th,
   17th, and 25th vision blocks, merges each in its own branch, and adds them at
   visual-token positions after the first three Thinker layers, respectively.
   These are extra feature paths for the same positions, not extra sequence tokens.

### Adapting it to D2-Omni

Start with the **frozen native encoder processing individual arriving frames**,
then test compression and integration. Its attention does not mix different
temporal groups, so making all vision attention block-causal is not the first
required change. Native two-frame video patches must wait for both frames;
using the image path repeats the current frame and avoids that wait.

Keep audio interaction at **80 ms**, but initially try **2–5 visual updates/s**
at processed resolutions of **224 or 448 pixels square**. These are experiment
settings, not measured latency guarantees. Encode asynchronously and insert each
completed update once at a legal D2 interval boundary, with its capture timestamp.
Between updates, the Thinker can attend to prior visual tokens in its context.

First preserve all 49 tokens at 224 × 224 (or 196 at 448 × 448) and all three
DeepStack paths in a one-example integration smoke test. Then train and compare
compressors with budgets such as **16, 4, and 1 token per visual update**. The
proposal's one token per 80 ms is a separate, more aggressive target: it requires
a defined causal update policy and training, and may lose small-object/OCR detail.

The concrete integration points, causal timing rules, proposed distillation
targets, and measurement plan are in [the architecture notes](docs/architecture.md#vision-adaptation-plan).
The imported D2 loader currently deletes `thinker.visual`; vision integration
and streaming training are still to implement.

## Working on the backbone

`model/backbone` was cloned from D2 and imported as ordinary tracked source files.
Edit it directly and commit changes in this repository. It is not a separate
nested Git repository. The imported commit is recorded in
[UPSTREAM.json](model/backbone/UPSTREAM.json); the local `d2-upstream` remote points
to the original repository. This project's `origin` remote is
[penguinfish1688/6.4610-group-project](https://github.com/penguinfish1688/6.4610-group-project).

D2's optional benchmark dependencies remain pinned submodules, registered in
the root `.gitmodules`. Fetch them only when needed, from this directory:

```bash
git submodule update --init --recursive
```

The original D2 source is currently unchanged apart from its provenance file.
Its loader removes `qwen.thinker.visual`; the [integration notes](docs/architecture.md)
identify this and the additional changes needed for vision support.

## Team

| Member | Contact | GitHub | Current ownership |
| --- | --- | --- | --- |
| Aidan Duncan | azd@mit.edu · 781-240-9418 | [Dunann](https://github.com/Dunann) | To be selected |
| Cheng Kuang Chang (CK) | chang168@mit.edu · 617-251-2024 | [penguinfish1688](https://github.com/penguinfish1688) | Stage I vision encoder and dataset |
| Arthur Ferencei | amferenc@mit.edu · 617-216-4243 | — | To be selected |

Project proposal: [Overleaf](https://www.overleaf.com/project/6ad28bbc6b34110796db720f).

Claim a task and add a short plan in [docs/tasks.md](docs/tasks.md). Record progress
with your name, date, artifacts, and next step in [docs/updates.md](docs/updates.md).

## Background

D2 first distills a causal audio encoder, then fine-tunes on aligned full-duplex
conversations. The [upstream repository](https://github.com/penguinfish1688/D2-dialogue-to-duplex)
reports 99.2% turn-taking success, 99.5% interruption success, about 0.4-second
interruption latency, and a 70.07 VoiceBench score for its Qwen3-Omni 80-ms model.
These are **D2 baseline results**, not D2-Omni results.

References: [D2 paper supplied by CK](https://drive.google.com/file/d/15YmwYVZDxiOqbLo6My9oOs07PegfrQU1/view),
[Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni),
[pinned vision source](https://github.com/huggingface/transformers/blob/v5.13.0/src/transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py).
The extracted vision code retains its Apache-2.0 license and attribution.
