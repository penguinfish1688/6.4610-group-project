# Build audiovisual training data without the SLS cluster

`scripts/av_dataset/` plans and builds training episodes that contain real video. It produces
the same prepared tensor format as the released step-9,000 data, so `scripts.train_omni` reads
it through a manifest. It complements the [audio-only builder](data-pipeline.md).

**Status:** the default plan was built on ORCD CPUs on 2026-12-04 and is published as
[azduncan/D2-Omni-mix-v2-training-data](https://huggingface.co/datasets/azduncan/D2-Omni-mix-v2-training-data)
(revision `5ac54dd0eb1f966951e111316343500949d86bad`): 233 conversation files, 6,325 of
the 6,328 planned episodes, 30.5 GB. The output matches the released AVQA tensors in format,
system prompt, feature shapes and timing, and the combined manifest passes the trainer's
data loader. The mix-v2 run completed 3,000 updates on the published data with one H100
and a frozen Talker. [Checkpoint and training results](releases/mix-v2-step3000/README.md)

To train on the published files, download them instead of running steps 1 to 4, then run
step 5:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('azduncan/D2-Omni-mix-v2-training-data', repo_type='dataset', revision='5ac54dd0eb1f966951e111316343500949d86bad', local_dir='data/processed/av-v2')"
```

## What it makes

| Source name | Episode | Purpose |
| --- | --- | --- |
| `avqa_shuffled` | AVQA clip, then the spoken question with its four options in a new random order | More AVQA data without fixed answer positions |
| `avqa_shuffled`, input removed | Same, with the video hidden or the scene sound muted (training split only) | Keep the model able to answer from one input |
| `av_match` | A clip with its own sound or another clip's sound, then "does the sound match the video?" | A task neither input can answer alone |

Every answer is a choice letter and its wording (`C. hail`, `A. Yes`), so the existing AVQA
system prompt and the evaluation scorer apply unchanged.

## Steps

Steps 1, 2 and 5 need no GPU and no packages beyond Python itself. Step 3 runs in its own
Python environment.

```bash
# 1-2. Fetch the official question files, plan the episodes, and download their clips.
#      One command; rerun it to resume. On ORCD it can also be submitted with sbatch.
bash scripts/av_dataset/orcd_download.sh

#      The same steps one at a time:
python -m scripts.av_dataset.download annotations --output data/raw/avqa/annotations
python -m scripts.av_dataset.download list --output data/raw/avqa/mirror.json
python -m scripts.av_dataset.plan   --annotations data/raw/avqa/annotations   --available data/raw/avqa/mirror.json   --earlier-release data/processed/step9000-release   --output data/raw/av-v2
python -m scripts.av_dataset.download fetch --listing data/raw/avqa/mirror.json   --clips data/raw/av-v2/clips.txt --output data/raw/av-v2

# 3-5. Synthesize the speech, build the tensors, and combine them with the release.
#      "setup" runs once and needs internet; the other commands do not. Every command
#      continues where an interrupted run stopped, so run or submit it again.
bash scripts/av_dataset/orcd_build.sh setup
#      Then one of:
bash scripts/av_dataset/orcd_build.sh             # on a machine with a GPU, no Slurm
mkdir -p logs && sbatch --partition=mit_normal_gpu --gpus=1 scripts/av_dataset/orcd_build.sh
bash scripts/av_dataset/orcd_build_cpu.sh         # ORCD without a GPU: 16 parallel CPU jobs

#      The same steps one at a time:
# 3. Synthesize the questions and answers into data/raw/av-v2/speech/. Rerun to resume.
#    Use a separate environment: pip install kokoro soundfile
python -m scripts.av_dataset.synthesize --speech data/raw/av-v2/speech.jsonl \
  --assistant-voice af_heart --user-voices af_bella am_adam af_nicole am_michael --speed 1.2

# 4. Build tensors (one GPU; loads the vision encoder and Mimi, not the 30B model).
#    After an interruption, add --resume to continue in the same output folder.
python -m scripts.av_dataset.build \
  --episodes data/raw/av-v2/episodes.jsonl \
  --output data/processed/av-v2 --bundle weight/base_1030 --device cuda

# 5. Combine with the released InstructS2S conversations and write a training config.
python -m scripts.av_dataset.merge \
  --datasets data/processed/step9000-release data/processed/av-v2 \
  --pattern instructs2s_dynamic avqa_shuffled avqa_shuffled av_match av_match \
  --output data/processed/mix-v2.json
```

Notes on the steps:

- **Voices** in step 3 are a choice, not a match to the original data. The planned training
  run freezes the Talker, so the answer speech is only heard by the model, never a training
  target, and its voice does not have to match the original.
- **Kokoro's environment** must be separate because Kokoro installs a newer PyTorch than the
  version the model is pinned to. The synthesis script imports no model code.
- **Step 4 only needs part of the bundle:** the small files in `base_model/` (tokenizer and
  processor settings) and `vision_encoder/`, about 1.1 GB, plus Mimi from Hugging Face.
- **Unusable clips** (no sound track, too few frames, unreadable file) are skipped and listed
  in `provenance.json`; they do not stop the build.
- **Step 5** needs the complete step-9,000 release, including its InstructS2S files. The
  pattern is the order in which the trainer visits sources; repeat a name to train on it more.

## Train on the result

The training config that step 5 writes freezes the Talker (`freeze_talker`): only the text
loss is trained, so the Thinker adapters and the two visual-lane vectors change and the
Talker's weights do not. The speech-code loss is still logged. `gpu_name` is text every GPU's
name must contain; the default is `A6000`, and `orcd_build.sh` writes an empty string, which
accepts any GPU. The four-rank commands below use one node with four GPUs of at least 48 GB each
and about 400 GB of host memory.

On a machine with four A6000 GPUs, as in the [step-9,000 recipe](../data/releases/step9000/TRAINING.md):

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Optional short test first: 8 updates on the release data with the Talker frozen.
torchrun --standalone --nnodes=1 --nproc-per-node=4 \
  --module scripts.train_omni --config configs/train-orcd-test.json
torchrun --standalone --nnodes=1 --nproc-per-node=4 \
  --module scripts.train_omni --config data/processed/mix-v2-train-config.json
```

The config holds absolute paths, so write it on the machine that trains (step 5). The run
starts from the original D2 weights (`weight/base_1030/base_d2`), not from step 9,000, runs
3,000 updates, and writes checkpoints to `data/processed/mix-v2-run/`.

On ORCD:

```bash
mkdir -p logs
sbatch scripts/av_dataset/orcd_train.sbatch        # the short test
sbatch scripts/av_dataset/orcd_train.sbatch data/processed/mix-v2-train-config.json
```

ORCD allows four GPUs per user only on `mit_preemptable`, and that partition's per-user
memory limit (4 TB) counts all of the user's running jobs.

The completed single-H100 run exercised `freeze_talker`, the H100 device check and the combined manifest. The eight-update smoke test verified checkpoint reload before the 3,000-update run.

## Size of the default plan

Measured on the ORCD build of the default 3,000 + 3,000 training episodes (speed 1.2):

| Item | Amount |
| --- | --- |
| Clips downloaded | 3,200 clips, 3.1 GB |
| Sentences synthesized | 4,348 |
| Training audio | 24.1 hours of `avqa_shuffled` (117 conversations) and 22.0 hours of `av_match` (108) |
| Development audio | 1.0 hour of `avqa_shuffled` (4 conversations, 128 episodes) and 1.5 hours of `av_match` (4, 200 episodes) |
| Prepared tensors | 30.5 GB in 233 files |
| Episodes skipped | 3 of 6,328 (listed in `provenance.json`) |

As 16 parallel CPU jobs (`orcd_build_cpu.sh`), speech synthesis took 13 to 47 minutes per
job with 4 CPUs, and the tensor build 12 to 74 minutes per job with 8 CPUs, apart from one
slow node. GPU build time is not measured.

The mirror has 9,982 clips, of which 6,580 can be used for training.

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

- **Voice and speed.** The spoken wording follows the recorded step-9,000 demo inputs
  ("Listen to the preceding audio. ... Choices: A. ... Say only the correct choice letter ...
  Do not say anything else."), transcribed from two recordings. The original voice and speed
  are not recorded. Kokoro's `af_heart` at speed 1.0 takes 19.5 seconds for a question the
  original speaks in about 16, so `orcd_build.sh` uses speed 1.2. If the Talker is trained
  rather than frozen, the answer voice must match the original, which is still unknown.
- **Interrupt class.** `interrupt_end_weight_class` is set to 1 at every `INTERRUPT`, as in the
  released AVQA tensors. The audio-only builder writes zeros there, which the model's input
  check appears to reject; that should be confirmed before training on its output.
- **Muted scenes.** A muted scene is exact silence. At the start of a conversation the audio
  features sit at the absolute floor (-1.5); later in a conversation they sit at the running
  floor, like any pause. A fresh evaluation session sees the first kind.
- **Evaluation set.** Probe episodes come from the official training file. The mirror also
  holds 2,950 official test clips; see [test-evaluation.md](test-evaluation.md) for the test set built from them.
- **Speaker ID.** The released tensors carry `speaker_ids`; this builder omits it, as the
  audio-only builder does, so the model's default speaker is used.
