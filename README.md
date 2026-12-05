# D2-Omni

NLP group project: extend [Dialogue-to-Duplex (D2)](https://github.com/penguinfish1688/D2-dialogue-to-duplex)
with streaming vision so an assistant can **see, listen, and speak simultaneously**.
We reuse Qwen3-Omni's pretrained visual understanding and D2's full-duplex speech
pipeline instead of training an omni model from scratch.

The mix-v2 run completed 3,000 updates on one H100 with the Talker frozen. Fixed development text loss fell from 1.829 to 0.164, and codec loss stayed near 0.307. The 128-clip AVQA comparison is pending. [Checkpoint, training log and results](docs/releases/mix-v2-step3000/README.md)

**Step-9,000 release.** Four-position audiovisual training ran on SLS with the
Qwen D2 80-ms checkpoint, real AVQA video, and InstructS2S placeholder images.
The initial run completed 1,000 updates, with fixed development loss changing
from 2.104 to 0.734 and a median step time of 8.08 seconds on four A6000 GPUs.
The continuation targeted 10,000 total updates and reduced speech-code EOS CE
weight from 20 to 5, restoring model, optimizer, scheduler, RNG, and XL state.
The vision encoder remains frozen; this recipe uses resizing without distillation.

Initial free-running inference at the 20×-EOS checkpoint completed three
development examples: one of two AVQA answers matched its reference, and
InstructS2S produced sensible full text but speech ended after the introduction.
At update 2,000, the same InstructS2S example speaks all three tips, confirmed
by ASR, with 6.24 seconds of active speech versus 1.92 seconds previously.
Both AVQA answers are unchanged. Broader speech completion still needs evaluation.

The earlier run stopped after update 9,033, with the complete step-9,000 checkpoint
retained. The [recorded demos](demo/checkpoint-9000/README.md) contain two real-video
AVQA examples and one InstructS2S example with its actual placeholder image. Each
MP4 includes synchronized input audio, generated speech, waveforms, and streaming
text. InstructS2S speaks its full longer answer; AVQA remains one correct answer
out of these two development examples.

The exact [checkpoint-9,000 training dataset](https://huggingface.co/datasets/penguinfish1688/D2-Omni-step9000-training-data)
contains 75 prepared files (6.97 GB), including the separate development split.
Follow the [two-phase training recipe](data/releases/step9000/TRAINING.md) to
train from the base D2 checkpoint, or use the [audio data pipeline](docs/data-pipeline.md)
to turn your own paired audio and assistant transcripts into trainable tensors
with streaming Mimi codec targets. Both paths use a portable manifest and avoid
the private SLS source-data loaders.

The [experimental, unfinished `base_1030` weight release](weight/base_1030/README.md)
contains the base D2 model, our step-9,000 fine-tuned components, and the three
demo inputs. Download from Hugging Face into **`weight/base_1030/`** with
`python -m scripts.download_release`, then follow the reproduction instructions.

The [narrated architecture video](demo/architecture/README.md) explains the audio
and vision encoders, four-position streaming inference, task prompts, aligned
training sequences, and 90-second Transformer-XL chunks with detached memory.

## Repository layout

```text
data/
  stage1/                 Native vision resizing and feature preparation (CK)
  stage2/                 Synchronized audiovisual conversation preparation
  examples/               Small illustrative manifests, without media
model/
  backbone/               D2 source, tracked directly in this repository
    qwen3-omni-D2/         Main backbone to modify for vision integration
  vision_encoder/         Editable Qwen3-Omni vision tower and provenance
configs/                  Vision settings and SLS training recipe
scripts/                  Dataset preparation, XL training, checkpoint utilities
tests/                    Vision, four-position layout and XL recurrence checks
evaluation/               Benchmark protocol and planned evaluation work
demo/                     Recorded inference videos and live-demo plan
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

The current implementation supports audiovisual training and short inference
examples. Broader speech completion checks, visual ablations, official test evaluation,
and the live demo remain to be completed. GRPO is a later stretch goal.

## Approach

**Vision frontend.** Sample video at 1 fps and resize each independent image to
96x128 pixels (height x width). The native 16-pixel patches and 2x2 spatial merger
produce 12 tokens per image. Keep the encoder frozen and retain its DeepStack
features. Distribute 24 visual tokens plus one visual padding slot over 25 native
80-ms ticks. Distillation and a learned compressor are unnecessary for this first
version.

**Audiovisual full-duplex SFT.** Start from the Qwen D2 80-ms checkpoint and use
the native D2 training groups, control signals, and separate conversation
and AVQA system prompts, with an explicit speech EOS loss override. Train on
InstructS2S with an encoded fixed random placeholder image and AVQA with real
video aligned to its scene audio. These are
the only two sources. Shared LSKV audio datasets are read-only; derived data and
caches belong to D2-Omni. Use the official AVQA train/test split, including keeping
`val_qa.json` out of training. See [the SLS run config](configs/train-sls.json).

The current SLS recipe uses RMS +6-frame control placement, conversations of at
least 720 seconds, and Transformer-XL training with 90-second chunks and
90 seconds of detached KV memory. Frozen routed experts use D2's INT8 format;
selected expert weights and the remaining decoder parameters are sharded across
four A6000 GPUs. Full chunks use native lower-right causal FlashAttention;
padded chunks retain the explicit D2 mask.

The initial working corpus contains 63 InstructS2S training conversations and
192 real-video AVQA training clips. Separate development conversations come
from training-source media; official test media is excluded. The prepared data
audit and exact source manifest are stored with each run under `runs/`.

On SLS, submit and inspect the run with:

```bash
sbatch scripts/train_omni.sbatch
python scripts/training_status.py
```

Training was stopped for inference after update 1,000, then submitted for
continuation with 5× speech-code EOS weighting. Text RESPONSE/INTERRUPT weighting
remains 20×. To run held-out examples with their original training prompts and
generated self-audio feedback:

```bash
sbatch scripts/infer_omni.sbatch
```

The inference script restores all four checkpoint shards, keeps the waveform
renderer, and runs two real-video AVQA examples plus one InstructS2S example
with its encoded placeholder. Outputs include input/output WAVs, generated text,
frame traces, and a local HTML comparison under `runs/inference-step1000/`.
The default output path names the initial experiment; choose a new `--output`
directory when evaluating later checkpoints to preserve those results.
After inference, independently transcribe the speech and package short clips:

```bash
bash scripts/sls_python.sh -m scripts.transcribe_inference
python -m scripts.package_inference
```

`scripts/sls_python.sh` uses the shared read-only CUDA 12.6 runtime inside its
container. Checkpoints resume automatically from the run's `latest.json`.
The total step limit can be increased on resume; validation and checkpoint
intervals, checkpoint retention, and the explicit speech-code EOS loss weight
can also change. Other
training settings and source selection must match the checkpoint. The longer
run validates every 100 updates, reports each source separately, and saves every 250,
at shutdown, and at its final update. Only the latest complete checkpoint is
retained; older weights are removed after all new rank shards and their manifest
are published. The step-1,000 and step-2,000 weights were pruned at the user's
request after the personal storage quota was exhausted; their saved inference
audio and reports remain available. The run retains D2's native learning-rate
schedule, which reaches its minimum rates at update 2,000.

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
python -m pip install -c model/backbone/qwen3-omni-D2/configs/requirements.txt -e '.[data,dev]'
python -m pytest -q tests
python -m ruff check .
```

The D2 runtime has additional GPU/driver and system dependency requirements; use
the imported [installation guide](model/backbone/README.md#installation) as the
source of truth. Run model inference and training on an allocated ORCD GPU, with
model/download caches on scratch or pool. Use `HF_HOME` to select the cache path.
Confirm current ORCD partitions, GPU limits, and storage quotas for your account
before planning runs; the project notes' quotas are planning assumptions.

On the existing SLS installation, `bash scripts/sls_python.sh -m pytest -q tests`
uses the shared read-only runtime. The wrapper and Slurm files contain the SLS
paths and allocation settings; adapt those paths for another installation.
Independent speech transcription additionally requires `sherpa_onnx` and the
local ASR model paths configured in `scripts/transcribe_inference.py`.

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

The first implementation processes one 96 × 128 frame per second and feeds all
12 merged tokens and their DeepStack features into the 80-ms duplex loop. The
October 16 proposal below describes additional settings to explore.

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

The D2 source now includes the optional fourth visual position, DeepStack
injection, and matching cache accounting. The loader removes the original visual
tower; training prepares features with the separately loaded frozen encoder.
See the [integration notes](docs/architecture.md) for the current contract.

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
