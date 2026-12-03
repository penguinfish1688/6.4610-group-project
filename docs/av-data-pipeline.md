# Build audiovisual training data without the SLS cluster

`scripts/av_dataset/` plans and builds training episodes that contain real video. It produces
the same prepared tensor format as the released step-9,000 data, so `scripts.train_omni` reads
it through a manifest. It complements the [audio-only builder](data-pipeline.md).

**Status:** the planner has been run on the official AVQA annotations. The builder is tested
on CPU with small generated clips and stand-ins for the speech codec and vision encoder. It has
not yet been run with the real models, and no model has been trained on its output.

## What it makes

| Source name | Episode | Purpose |
| --- | --- | --- |
| `avqa_shuffled` | AVQA clip, then the spoken question with its four options in a new random order | More AVQA data without fixed answer positions |
| `avqa_shuffled`, input removed | Same, with the video hidden or the scene sound muted (training split only) | Keep the model able to answer from one input |
| `av_match` | A clip with its own sound or another clip's sound, then "does the sound match the video?" | A task neither input can answer alone |

Every answer is a choice letter and its wording (`C. hail`, `A. Yes`), so the existing AVQA
system prompt and the evaluation scorer apply unchanged.

## Steps

```bash
# 1. Plan (no GPU, no media). Needs the official train_qa.json and val_qa.json.
python -m scripts.av_dataset.plan \
  --annotations data/raw/avqa/annotations \
  --earlier-release data/processed/step9000-release \
  --output data/raw/av-v2

# 2. Download the clips in data/raw/av-v2/clips.txt into data/raw/av-v2/videos/.
# 3. Synthesize each line of data/raw/av-v2/speech.jsonl to its `path` under data/raw/av-v2/.

# 4. Build tensors (one GPU; loads the vision encoder and Mimi, not the 30B model).
python -m scripts.av_dataset.build \
  --episodes data/raw/av-v2/episodes.jsonl \
  --output data/processed/av-v2 --bundle weight/base_1030 --device cuda

# 5. Combine with the released InstructS2S conversations and write a training config.
python -m scripts.av_dataset.merge \
  --datasets data/processed/step9000-release data/processed/av-v2 \
  --pattern instructs2s_dynamic avqa_shuffled avqa_shuffled av_match av_match \
  --output data/processed/mix-v2.json
```

Steps 2 and 3 have no script yet. Step 3 needs the voice settings used for the original data.
Step 5 needs the complete step-9,000 release, including its InstructS2S files. The pattern is
the order in which the trainer visits sources; repeat a name to train on it more often.

## Rules the planner applies

- Every source video in the official test file (`val_qa.json`) is excluded.
- One clip per source video. Training and probe splits never share a source video, including
  the donor of a swapped sound.
- With `--earlier-release`, the earlier probe videos stay out of the new training split, so the
  existing 128-clip development set remains usable. New probe clips are new to both releases.
- Inputs are removed only in the training split. A training episode never loses both inputs.
- Half of the `av_match` episodes are matched and half are swapped. "Yes" and "No" change
  places at random.
- The plan is fixed by `--seed`.

## Timeline of one episode

Measured from the released AVQA tensors and reproduced by the builder:

1. The clip's video and scene sound start at tick 0. One image per started second.
2. The spoken question starts on the first tick after the clip ends. No more video is sent.
3. `INTERRUPT` is six ticks after the question starts; `RESPONSE` is six ticks after it stops.
4. The answer's text and speech start on the next tick.
5. Eleven ticks follow the end-of-speech code before the next episode.

The scene sound is not trimmed or normalized. A swapped sound is cut or zero-padded to the
length of the clip being shown.

## Known gaps

- The spoken wording of the original AVQA questions is not recorded in this repository. The
  planner says `question A. option. B. option. C. option. D. option.`
- `interrupt_end_weight_class` is set to 1 at every `INTERRUPT`, as in the released AVQA
  tensors. The audio-only builder writes zeros there, which the model's input check appears to
  reject; that should be confirmed before training on its output.
- Probe episodes come from the official training file. An official-test evaluation set is a
  separate step.
