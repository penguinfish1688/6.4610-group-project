#!/usr/bin/env bash
#SBATCH --job-name=d2-omni-clips
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/clips-%j.out
#SBATCH --error=logs/clips-%j.err
# Fetch the AVQA question files, plan the audiovisual episodes, and download their clips.
# No GPU or extra Python packages are needed. Run from the repository root, either way:
#   bash scripts/av_dataset/orcd_download.sh
#   mkdir -p logs && sbatch scripts/av_dataset/orcd_download.sh
# Rerun the same command to resume. Settings (all optional):
#   OUT=data/raw/av-v2   folder for the plan, clips and speech
#   PLAN_ARGS="..."      extra planner options, e.g. "--avqa-train 2000 --match-train 2000"
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
module load miniforge 2>/dev/null || true
PYTHON="${PYTHON:-python}"
RAW="${RAW:-data/raw/avqa}"
OUT="${OUT:-data/raw/av-v2}"
EARLIER="${EARLIER:-data/processed/step9000-release}"

if [ ! -f "$EARLIER/probe.jsonl" ]; then
  echo "Missing $EARLIER. Run: python -m scripts.evaluation.download_data" >&2
  exit 1
fi
"$PYTHON" -m scripts.av_dataset.download annotations --output "$RAW/annotations"
[ -f "$RAW/mirror.json" ] || "$PYTHON" -m scripts.av_dataset.download list --output "$RAW/mirror.json"
if [ ! -f "$OUT/episodes.jsonl" ]; then
  # shellcheck disable=SC2086
  "$PYTHON" -m scripts.av_dataset.plan --annotations "$RAW/annotations" \
    --available "$RAW/mirror.json" --earlier-release "$EARLIER" --output "$OUT" ${PLAN_ARGS:-}
fi
"$PYTHON" -m scripts.av_dataset.download fetch --listing "$RAW/mirror.json" \
  --clips "$OUT/clips.txt" --output "$OUT"
echo "Clips are in $OUT/videos. Next: synthesize $OUT/speech.jsonl (docs/av-data-pipeline.md, step 3)."
