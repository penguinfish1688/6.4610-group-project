#!/usr/bin/env bash
#SBATCH --job-name=d2-omni-build
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/build-%j.out
#SBATCH --error=logs/build-%j.err
# Synthesize the planned speech, build the training tensors, and combine them with the
# step-9,000 release. Run from the repository root, after orcd_download.sh:
#   bash scripts/av_dataset/orcd_build.sh setup         # once, on a login node
# then either one GPU job:
#   mkdir -p logs && sbatch --partition=mit_normal_gpu --gpus=1 scripts/av_dataset/orcd_build.sh
# or, when the GPU queue is slow, parallel CPU jobs:
#   bash scripts/av_dataset/orcd_build_cpu.sh
# "setup" creates the speech environment and downloads the speech and codec models and the
# step-9,000 release, so the jobs need no internet. Every stage continues where an
# interrupted run stopped; submit it again. Settings (all optional):
#   OUT=data/raw/av-v2          plan, clips and speech, from orcd_download.sh
#   BUILT=data/processed/av-v2  tensors
#   MIX=data/processed/mix-v2.json   combined manifest for training; MIX=none builds only
#                               the tensors, e.g. for a test set from plan_test
#   ASSISTANT_VOICE, USER_VOICES, SPEED   Kokoro settings
#   DEVICE=cuda or cpu          default: cuda when the job has a GPU
# Stages (first argument): setup, all (default), synthesize, check, build, finish. The
# last four are the parts of "all" that orcd_build_cpu.sh runs as separate jobs.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
module load miniforge 2>/dev/null || true
if [ -z "${PYTHON:-}" ] && [ -d "${D2_OMNI_ENV:-$PWD/.venv}/conda-meta" ]; then
  source activate "${D2_OMNI_ENV:-$PWD/.venv}"
fi
PYTHON="${PYTHON:-python}"
SPEECH_PYTHON="${SPEECH_PYTHON:-$PWD/.venv-speech/bin/python}"
OUT="${OUT:-data/raw/av-v2}"
BUILT="${BUILT:-data/processed/av-v2}"
MIX="${MIX:-data/processed/mix-v2.json}"
RELEASE="${RELEASE:-data/processed/step9000-release}"
BUNDLE="${BUNDLE:-weight/base_1030}"
ASSISTANT_VOICE="${ASSISTANT_VOICE:-af_heart}"
USER_VOICES="${USER_VOICES:-af_bella am_adam af_nicole am_michael}"
SPEED="${SPEED:-1.2}"
if [ -z "${DEVICE:-}" ]; then
  if nvidia-smi -L >/dev/null 2>&1; then DEVICE=cuda; else DEVICE=cpu; fi
fi
STAGE="${1:-all}"
# Parallel jobs take their share of the work from the Slurm array index.
SHARD="${SLURM_ARRAY_TASK_ID:-0} ${SHARDS:-1}"
THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface-download}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$PWD/.cache/pip}"  # Keep downloads out of the home quota.
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

if [ ! -f "$OUT/speech.jsonl" ]; then
  echo "Missing $OUT/speech.jsonl. Run scripts/av_dataset/orcd_download.sh first." >&2
  exit 1
fi
if [ ! -d "$BUNDLE/base_model" ] || [ ! -d "$BUNDLE/vision_encoder" ]; then
  echo "Missing $BUNDLE/base_model or $BUNDLE/vision_encoder (see weight/base_1030/README.md)." >&2
  exit 1
fi

synthesize() {  # Extra options follow, e.g. --warm-up or --shard INDEX COUNT.
  # shellcheck disable=SC2086
  "$SPEECH_PYTHON" -m scripts.av_dataset.synthesize --speech "$OUT/speech.jsonl" \
    --assistant-voice "$ASSISTANT_VOICE" --user-voices $USER_VOICES --speed "$SPEED" "$@"
}

build() {  # Extra options follow, e.g. --check-only or --shard INDEX COUNT.
  # shellcheck disable=SC2086
  "$PYTHON" -m scripts.av_dataset.build --episodes "$OUT/episodes.jsonl" --output "$BUILT" \
    --bundle "$BUNDLE" --device "$DEVICE" --workers "$THREADS" --resume ${BUILD_ARGS:-} "$@"
}

speech_device() {  # The GPU, if the job has one and the speech environment's PyTorch supports it.
  if [ "$DEVICE" = cuda ] && "$SPEECH_PYTHON" -c \
    "import sys, torch; sys.exit(not torch.cuda.is_available())" 2>/dev/null; then
    echo cuda
  else
    echo cpu
  fi
}

finish() {
  if [ ! -f "$BUILT/manifest.json" ]; then build; fi
  if [ "$MIX" = none ]; then
    echo "The tensors are ready: $BUILT"
    return
  fi
  if [ ! -f "$MIX" ]; then
    # The Talker is frozen, and any GPU type is accepted (the trainer still needs four).
    "$PYTHON" -m scripts.av_dataset.merge --datasets "$RELEASE" "$BUILT" --bundle "$BUNDLE" \
      --pattern instructs2s_dynamic avqa_shuffled avqa_shuffled av_match av_match \
      --gpu-name "" --output "$MIX"
  fi
  echo "Training data is ready: $MIX"
  echo "Next: sbatch scripts/av_dataset/orcd_train.sbatch ${MIX%.json}-train-config.json"
}

if [ "$STAGE" = "setup" ]; then
  if [ ! -x "$SPEECH_PYTHON" ]; then
    "$PYTHON" -m venv "$PWD/.venv-speech"
    # The CPU build of PyTorch is a small download and enough for speech synthesis. For
    # synthesis on a GPU, set SPEECH_TORCH_INDEX=https://pypi.org/simple (several GB).
    "$SPEECH_PYTHON" -m pip install --quiet torch \
      --index-url "${SPEECH_TORCH_INDEX:-https://download.pytorch.org/whl/cpu}"
    "$SPEECH_PYTHON" -m pip install --quiet kokoro soundfile
  fi
  # One sentence per voice downloads the speech model, every voice, and the text front end.
  synthesize --device cpu --warm-up
  "$PYTHON" -c "from huggingface_hub import snapshot_download; from scripts.prepare_audio_dataset import MIMI_REVISION; snapshot_download('kyutai/mimi', revision=MIMI_REVISION)"
  # The complete step-9,000 release (about 7 GB): training reuses its InstructS2S conversations.
  "$PYTHON" -c "
import json, sys
from huggingface_hub import snapshot_download
pin = json.load(open('data/releases/step9000/hub.json'))
snapshot_download(pin['repo_id'], repo_type='dataset', revision=pin['revision'],
                  local_dir=sys.argv[1], token=False)
" "$RELEASE"
  (cd "$RELEASE" && sha256sum -c --quiet SHA256SUMS)
  echo "Setup is complete."
  exit 0
fi

if [ ! -x "$SPEECH_PYTHON" ]; then
  echo "Run first on a login node: bash scripts/av_dataset/orcd_build.sh setup" >&2
  exit 1
fi
export HF_HUB_OFFLINE=1
# shellcheck disable=SC2086
case "$STAGE" in
  all) synthesize --device "$(speech_device)"; finish ;;
  synthesize) synthesize --device "$(speech_device)" --shard $SHARD ;;
  check) build --check-only ;;
  build) build --shard $SHARD ;;
  finish) finish ;;
  *) echo "Unknown stage: $STAGE" >&2; exit 1 ;;
esac
