#!/usr/bin/env bash
#SBATCH --job-name=d2-fdb
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --gpus=l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=180G
#SBATCH --time=02:30:00
#SBATCH --requeue
#SBATCH --output=logs/fdb-%A_%a.out
#SBATCH --error=logs/fdb-%A_%a.err
# Generate Full-Duplex-Bench v1.0 responses (scripts.evaluation.fdb generate), one shard per
# array task. Submit from the repository root after: mkdir -p logs
#   sbatch --array=0-7 scripts/evaluation/orcd_fdb.sbatch --data fdb/v1.0 \
#     --bundle weight/mix-v2-step3000 --output runs/fdb-mixv2
# An interrupted job continues where it stopped when submitted again.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
module load miniforge
source activate "${D2_OMNI_ENV:-$PWD/.venv}"
export HF_HOME="$PWD/.cache/huggingface-download"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
srun python -u -m scripts.evaluation.fdb generate "$@" \
  --shard "${SLURM_ARRAY_TASK_ID:-0}" "${SLURM_ARRAY_TASK_COUNT:-1}"
