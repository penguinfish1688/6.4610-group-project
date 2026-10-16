# Architecture and integration notes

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

Restoring the tower is necessary but insufficient: the current duplex runtime
does not feed video features into the Thinker.

## Proposed data flow

```text
camera -> timestamped frames -> native/streaming vision encoder -> compression --+
microphone ------------------> D2 causal audio encoder ------------------------+-> Thinker
delayed assistant audio -----> D2 self-audio lane ------------------------------+     |
                                                                                 text
                                                                                   |
                                                                            Talker -> speech
```

Keep the native encoder as a reference until profiling shows whether distillation
is necessary. The extracted tower exposes both merged visual tokens and DeepStack
features. The integration design must account for both, including position IDs,
visual-token masks, and where intermediate features enter the Thinker.

The initial vision budget is one token per 80-ms tick, but this trades spatial
detail against sequence length and latency. Evaluate larger budgets as a baseline.
Camera sampling, encoder execution cadence, and model interaction cadence are
separate settings. Define explicit missing-frame and stale-frame behavior.

The native patch embed groups frames temporally. A group is available only when
its last frame has arrived. Frame-by-frame image processing or a causal temporal
frontend may be useful, but either needs a measured baseline. Training may use a
teacher with richer context; student inputs and evaluation must stay causal.

## Stage II integration checklist

1. Keep or attach the local visual tower during backbone loading.
2. Define the compressed feature shapes and any DeepStack projection layers.
3. Extend data preparation and collation with timestamps, vision features, masks,
   and position information. Preserve D2's existing self-audio delay semantics.
4. Insert visual features in the same causal order during training and inference.
5. Update cache accounting, CUDA graph shapes, and any fixed prefill assumptions.
6. Overfit one video-QA example, then confirm that changing/removing its video
   affects the answer before scaling the dataset.
7. Recheck audio-only quality and interruption behavior after multimodal SFT.

Do not assume the proposal's `2k + 1 -> 3k + 1` prefill estimate describes the
current implementation exactly. The imported runtime documents environment,
delayed-self, and previous-text blocks. Derive the new token/caching budget from
the actual chosen insertion scheme, including visual merging and DeepStack.

The JSON files in `configs/` record starting research choices. There are no
Stage I/Stage II audiovisual training commands yet.

## Vision adaptation plan

This is a proposed implementation sequence for the supplied D2-Omni proposal,
not an already functioning streaming vision runtime. The native specifications
and PNG are in the [root README](../README.md#official-qwen3-omni-vision-encoder).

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
