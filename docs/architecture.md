# Architecture and integration notes

## Current first-version contract (CK, 2026-10-22)

- Initialize from the Qwen D2 80-ms release, with its original signal tokens
  and SFT parameter groups. The continuation uses speech-code EOS CE weight 5
  (initial run: 20); text RESPONSE/INTERRUPT weights remain 20. CK explicitly
  selected RMS +6-frame RESPONSE/INTERRUPT placement for both sources.
- Concatenate same-task data to at least 720 seconds. Train with 90-second
  chunks and 90 seconds of detached, frozen KV memory, carrying audio encoder,
  delayed-self, text/control and Talker state across chunks of each conversation.
  Save and restore that recurrence with model/optimizer checkpoints.
- Retain only the latest complete training checkpoint. Publish its verified
  rank-shard manifest before pruning superseded generations; synchronize all
  ranks and report cleanup failures to every rank.
- Use only InstructS2S and AVQA. InstructS2S receives a fixed seeded random RGB
  image encoded by the frozen native vision tower. AVQA receives its real video.
- Use `d2.prompts.task_system_prompt_token_ids`: `conversation` for InstructS2S
  and `avqa` for AVQA, retaining the original prompt wording for both tasks.
- Independently encode 1-fps images resized to 96x128 pixels, producing exactly
  12 merged tokens and their matching DeepStack features. No distillation.
- Keep four positions per audio tick: user audio, delayed self audio, vision,
  and previous text. Visual padding occupies a position but has no DeepStack
  injection. Every two seconds contain 24 real visual tokens and one pad.
- Timestamp video features on the same assembled timeline as scene audio.
  Never consume a frame before its capture timestamp; preserve the complete
  source clip rather than substituting a thumbnail or an audio-only AVQA row.
- AVQA `train_qa.json` is training; the official website calls `val_qa.json` the
  test set. Reserve it for final evaluation. Development probes come from
  disjoint source clips/conversations within the training sources.
- All shared LSKV data is read-only. D2-Omni owns its manifests, converted tensors,
  video frames/features, checkpoints, logs, and source symlinks.
- Allocation: one `a6` node, four RTX A6000 GPUs, 24 hours, FSDP sharding.
  The original one-hour AVQA wait fallback is retained in the preparation code;
  the current prepared corpus includes real AVQA video.

Executable work is in `scripts/train_omni.py`, `scripts/prepare_native_data.py`,
`scripts/prepare_avqa.py`, and `scripts/train_omni.sbatch`. Four-GPU training has
completed both source types, retained 4,500 detached Thinker cache tokens, and
passed checkpoint/optimizer/recurrence reload. The initial run completed 1,000
updates; fixed development loss declined from 2.104 to 0.734. Median step time
over its last 20 updates was 8.08 s; padded tail chunks use the slower
explicit-mask path. These are development losses, not official AVQA test results.

Free-running inference uses the exact training prompts and generated self-audio
feedback. At update 1,000, one of two development AVQA examples matched its
reference. InstructS2S generated a coherent full text reply but only spoke its
introduction. The loop continued after text completion; the Talker closed via
speech-code EOS without a new Thinker INTERRUPT. Target placement and native
EOS masking passed a full prepared-corpus audit. At update 2,000, the same
InstructS2S example speaks all three tips, confirmed by independent ASR; active
speech increases from 1.92 to 6.24 seconds. AVQA answers are unchanged. Broader
speech completion remains to be evaluated.

The initial corpus uses 63 InstructS2S training conversations and 192 AVQA
training clips, plus separate development media. It is an initial working
subset of the shared/official sources, not a full-data training run.

Full 80-ms chunks have ordinary causal serialization. The optimized attention
path uses PyTorch's lower-right causal bias to select FlashAttention even with
cached memory; partially padded chunks retain the original explicit mask.
Decoder attention and MLP recomputation preserve frozen KV prefixes and write
each live cache only once. Selected expert payloads use bit-preserving floating
storage for FSDP transport, with INT8 interpretation restored before compute.

## Existing D2

D2's Stage I learns a causal audio encoder by distilling the pretrained encoder.
Stage II trains full-duplex behavior on aligned user/assistant audio timelines.
The Qwen variant operates on native 80-ms frames and retains the pretrained
Thinker/Talker/speech generation components.

Relevant source entry points:

- `model/backbone/qwen3-omni-D2/model/loading.py`: loads Qwen and D2 weights;
  currently deletes `qwen.thinker.visual` to reduce audio-only runtime memory.
- `model/backbone/qwen3-omni-D2/model/duplex.py` and `model/base.py`: model behavior
  and training logic to inspect when adding the visual lane.
- `model/backbone/qwen3-omni-D2/inference/`: streaming inference implementation.
- `model/backbone/qwen3-omni-D2/training/`: prepared-tensor training entry points.
- `model/backbone/d2/SAMPLES.md`: existing audio/control/text tensor contract.

The training wrapper accepts frozen visual features and DeepStack embeddings,
inserting them at the fourth-stream layout's visual positions. The visual tower
is loaded separately during feature preparation.

## Implemented data flow

```text
camera -> timestamped 1-fps images -> resize -> frozen vision encoder -----------+
microphone ------------------> D2 causal audio encoder ------------------------+-> Thinker
delayed assistant audio -----> D2 self-audio lane ------------------------------+     |
                                                                                 text
                                                                                   |
                                                                            Talker -> speech
```

The extracted tower exposes both merged visual tokens and DeepStack features.
The implementation supplies matching visual masks and DeepStack features to
the native Thinker; visual padding uses a learned embedding without DeepStack.

The first-version vision budget is one slot per 80-ms tick, but this trades spatial
detail against sequence length and latency. Evaluate larger budgets as a baseline.
Camera sampling, encoder execution cadence, and model interaction cadence are
separate settings. Define explicit missing-frame and stale-frame behavior.

The native patch embed groups frames temporally. This version encodes each image
independently, duplicating that image across its temporal patch group through the
image processor. It consumes no future video frames. Any future temporal frontend
must preserve this causal availability constraint.

## Remaining evaluation and runtime work

- Check spoken-answer completion on more examples after the EOS-weight continuation.
- Measure the effect of changing or removing AVQA video, and evaluate the
  official test split only after selecting the training recipe.
- Recheck audio conversation quality, interruptions, and longer free-running
  audiovisual sessions.
- Adapt native CUDA graphs for DeepStack and measure end-to-end latency.

At the supported 80-ms cadence, each tick has three prefix positions (user audio,
delayed self audio, vision) and one previous-text position. Thinker XL memory
therefore retains 4,500 tokens for 1,125 ticks, in addition to prompt accounting.

`configs/train-sls.json` and `scripts/train_omni.sbatch` define the experimental
SLS training run. Eager visual inference is implemented; the original D2 CUDA
graphs have not been adapted for visual DeepStack injection.

## Vision adaptation plan

This was the October 16 proposal for adapting the native vision encoder. The
October 22 implementation uses 1-fps images at 96 × 128 pixels and keeps all
12 merged tokens per image. See the first-version contract above for the deployed
settings and the [root README](../README.md#official-qwen3-omni-vision-encoder)
for the native encoder specifications and diagram.

### 1. Establish a native incremental baseline

Use the official frozen tower with its checkpoint config and processor. Begin
with **individual images at 2–5 Hz**, at processed resolutions of 224 × 224 or
448 × 448, while the audio loop continues at 12.5 Hz. The image processor repeats
the same frame into the temporal dimension. This is an existing image-input
path, so neither a new temporal convolution nor a causal-attention conversion
is required for this first experiment. Compare this with real two-frame video
groups later, because duplicating an image removes within-pair motion information.

The native encoder's spatial attention is noncausal, but its attention segments
separate temporal groups. All pixels in an arrived frame are available together;
spatial bidirectionality does not require future video frames. A native video
patch does require **both** frames in its pair. Its earliest availability is
the second frame's arrival plus processing time, not the first frame's timestamp.
Waiting for one more sampled frame adds roughly one frame interval: about
33 ms at 30 fps or 200 ms at 5 fps, before compute. These are timing calculations,
not measured encoder latencies.

Keep the current audio schedule independent of the vision worker. Attach capture
and availability timestamps to each visual result; insert completed updates at
the next permitted interval boundary. If encoding falls behind, retain the newest
pending frame instead of accumulating an unbounded queue. Previously inserted
visual tokens remain visible in the Thinker's context until the context policy
evicts them; do not append an unchanged visual token block every audio tick by
default. A fixed-shape implementation may need explicit padding/masking, so this
requires changes to the imported runtime's cache and CUDA graph assumptions.

### 2. Restore the complete native visual path in D2

The first integration target is **one streaming video-QA example**, with all
native spatial tokens and DeepStack features, at a low visual update rate:

1. Change `model/backbone/qwen3-omni-D2/model/loading.py` so loading retains or
   attaches the pretrained visual tower instead of deleting it.
2. Add processed pixels, grid sizes, capture/availability timestamps, and visual
   masks to the sample/collation contract. Never insert a frame before its pixels
   and encoder result are available.
3. Extend the duplex input assembly in `model/duplex.py` and its inference path:
   place width-2048 visual embeddings into the Thinker's input sequence, with
   positions and attention/cache masks consistent with the native multimodal
   path and the D2 interval ordering. The audio-only runtime does not provide
   this simply by keeping the vision module in memory.
4. Carry the three width-2048 DeepStack tensors and add them at matching visual
   positions **after Thinker layers 0, 1, 2**. The source vision blocks are
   **8, 16, 24**; these are different index sets. Preserve the same visual-token
   ordering in all four output paths.
5. Check that changing the video changes the answer, then test an audio-only
   example and interruption behavior. Freeze the speech decoder initially.

The authoritative reference for these injections is the pinned Transformers
`Qwen3OmniMoeThinkerForConditionalGeneration` input assembly and
`Qwen3OmniMoeThinkerTextModel.forward`; the local tower returns the features but
does not perform the language-model injection itself.

### 3. Compress tokens before shrinking the encoder

For one processed image, the native final-token count is `(height/32)*(width/32)`:

| Processed image | Patch tokens in the tower | Native tokens sent to Thinker |
| --- | ---: | ---: |
| 224 × 224 | 196 | 49 |
| 448 × 448 | 784 | 196 |
| 768 × 768 | 2,304 | 576 |

An initial sweep can compare native tokens with **16, 4, and 1 token per visual
update**, at 2 Hz and 5 Hz. Use spatial pooling as a simple baseline, then try a
small learned-query cross-attention resampler. Its output width must be 2048.
Compress the main and all three DeepStack paths to the same number of aligned
slots, or explicitly train an ablation that removes DeepStack. Keeping native
DeepStack tensors while shortening only the main path creates a shape mismatch.

Arbitrary learned-query tokens have no inherent native 2D patch coordinates.
Define their position semantics and train the adapter/Thinker interface; do not
silently reuse the original dense image-grid metadata for a shorter sequence.
Coarse spatial pooling can preserve a coarser grid, but still requires matching
position and placeholder counts. This interface is part of the research work.

At 5 Hz, 16 tokens/update adds 80 visual sequence tokens/s; 4 adds 20/s.
The proposal's one token per **80 ms** is 12.5 tokens/s and is a different update
policy from one token per **frame update**. It is an aggressive compression target,
especially for reading text or locating small objects. No native encoder setting
automatically implements it. If a fixed visual slot is required every 80 ms,
define and train a causal state module that updates on new frames and emits the
latest state on each tick, including an explicit stale/missing-frame policy.

A compressor **after** the vision tower saves Thinker sequence/cache cost but
does not reduce the tower's own 27-block computation. If tower latency dominates,
first reduce frame rate or resolution, then consider a smaller student.

### 4. Distill only the component that needs acceleration

For a student with the same grid and feature shapes, freeze the native teacher
and regress its final merged features **and** its three DeepStack outputs (for
example, normalized MSE plus cosine loss). At each student timestamp, restrict
its input to arrived frames. If the teacher uses future context, label that as
privileged training supervision and never allow it into the evaluated student.

When token counts differ, an `MSE(student_tokens, teacher_tokens)` objective is
undefined without a correspondence. Use fixed aligned spatial pooling for
teacher targets, or train a resampler with a reconstruction/task objective and
then freeze it as a target generator for student distillation. Letting both
teacher targets and student features freely move under only a feature-matching
loss risks collapse. Videos suffice for aligned representation matching, but
preserving QA behavior after aggressive compression should also be validated
and trained with video-dependent questions.

Then run Stage II with synchronized user audio/video and assistant text/speech.
Begin with adapter-only or selective updates, keep the speech decoder frozen,
and mix audio-only D2 examples. Larger-scale streaming student training follows
only if the native baseline identifies a real compute bottleneck.

### 5. Measure the actual latency budget

On an allocated ORCD GPU, separately measure preprocessing, queue wait, vision
encoder, compression, Thinker prefill/decode, and speech generation/playback.
Report p50/p95 latency, peak memory, visual tokens/s, frame age at insertion,
dropped frames, audio deadline misses, and end-to-end response/interruption
latency. Sustained video throughput and audio deadline behavior both matter;
an 80-ms audio interval does not require each visual update to run at 12.5 Hz.

The vision tower's ~539M parameters occupy about **1.08 GB in BF16 weights alone**
(decimal GB); activations, workspaces, optimizer state, and the D2 backbone add
substantially more. Establish GPU memory and latency experimentally before choosing
a training configuration. Profile the 224/448 resolutions, update rates, and token
budgets above, then choose the least expensive setting that retains video QA quality.

These recommendations are derived from the
[official checkpoint](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct/blob/26291f793822fb6be9555850f06dfe95f2d7e695/config.json),
the [pinned model implementation](https://github.com/huggingface/transformers/blob/v5.13.0/src/transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py),
and the imported D2 source. Update rates, token budgets, and training objectives
above are proposed experiments, not official Qwen performance claims.
