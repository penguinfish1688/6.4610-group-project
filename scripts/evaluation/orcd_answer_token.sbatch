#!/usr/bin/env bash
#SBATCH --job-name=d2-answer-token
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --gpus=l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=180G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=logs/answer-token-%j.out
#SBATCH --error=logs/answer-token-%j.err
# Score multiple-choice answers with one forward pass per episode (scripts.evaluation.answer_token).
# Submit from the repository root after: mkdir -p logs
#   sbatch scripts/evaluation/orcd_answer_token.sbatch --bundle weight/mix-v2-step3000 \
#     --dataset data/processed/avqa-test --output runs/mix-v2-avqa-test
# Parallel jobs: add --array=0-3 to sbatch; each task scores a quarter of the files. Then
# combine them: python -m scripts.evaluation.answer_token --summarize --output runs/...
# An interrupted job continues where it stopped when submitted again.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
module load miniforge
source activate "${D2_OMNI_ENV:-$PWD/.venv}"
export HF_HOME="$PWD/.cache/huggingface-download"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
shard=()
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  shard=(--shard "$SLURM_ARRAY_TASK_ID" "$SLURM_ARRAY_TASK_COUNT")
fi
srun python -u -m scripts.evaluation.answer_token "$@" "${shard[@]}"
