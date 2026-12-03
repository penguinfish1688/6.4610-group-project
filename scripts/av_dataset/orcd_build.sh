#!/usr/bin/env bash
#SBATCH --job-name=d2-omni-build
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=1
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
#   mkdir -p logs && sbatch scripts/av_dataset/orcd_build.sh
# "setup" creates the speech environment and downloads the speech and codec models, so the
# job itself needs no internet. If the job stops early, submit it again and it continues.
# Without a GPU, add DEVICE=cpu (slower). Settings (all optional):
#   OUT=data/raw/av-v2          plan, clips and speech, from orcd_download.sh
#   BUILT=data/processed/av-v2  tensors
#   MIX=data/processed/mix-v2.json   combined manifest for training
#   ASSISTANT_VOICE, USER_VOICES, SPEED   Kokoro settings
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
DEVICE="${DEVICE:-cuda}"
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

if [ "${1:-}" = "setup" ]; then
  if [ ! -x "$SPEECH_PYTHON" ]; then
    "$PYTHON" -m venv "$PWD/.venv-speech"
    "$SPEECH_PYTHON" -m pip install --quiet kokoro soundfile
  fi
  # One sentence per voice downloads the speech model, every voice, and the text front end.
  # shellcheck disable=SC2086
  "$SPEECH_PYTHON" -m scripts.av_dataset.synthesize --speech "$OUT/speech.jsonl" \
    --assistant-voice "$ASSISTANT_VOICE" --user-voices $USER_VOICES --speed "$SPEED" \
    --device cpu --warm-up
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
  echo "Setup is complete. Next: mkdir -p logs && sbatch scripts/av_dataset/orcd_build.sh"
  exit 0
fi

if [ ! -x "$SPEECH_PYTHON" ]; then
  echo "Run first on a login node: bash scripts/av_dataset/orcd_build.sh setup" >&2
  exit 1
fi
export HF_HUB_OFFLINE=1
# shellcheck disable=SC2086
"$SPEECH_PYTHON" -m scripts.av_dataset.synthesize --speech "$OUT/speech.jsonl" \
  --assistant-voice "$ASSISTANT_VOICE" --user-voices $USER_VOICES --speed "$SPEED" \
  --device "$DEVICE"
if [ ! -f "$BUILT/manifest.json" ]; then
  "$PYTHON" -m scripts.av_dataset.build --episodes "$OUT/episodes.jsonl" --output "$BUILT" \
    --bundle "$BUNDLE" --device "$DEVICE" --resume ${BUILD_ARGS:-}
fi
if [ ! -f "$MIX" ]; then
  # The Talker is frozen, and any GPU type is accepted (the trainer still needs four).
  "$PYTHON" -m scripts.av_dataset.merge --datasets "$RELEASE" "$BUILT" --bundle "$BUNDLE" \
    --pattern instructs2s_dynamic avqa_shuffled avqa_shuffled av_match av_match \
    --gpu-name "" --output "$MIX"
fi
echo "Training data is ready: $MIX"
echo "Next: sbatch scripts/av_dataset/orcd_train.sbatch ${MIX%.json}-train-config.json"
