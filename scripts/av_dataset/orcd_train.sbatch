#!/usr/bin/env bash
#SBATCH --job-name=d2-omni-train
#SBATCH --partition=mit_preemptable
#SBATCH --gpus=l40s:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=400G
#SBATCH --time=10:00:00
#SBATCH --signal=USR1@300
#SBATCH --output=logs/train-%j.out
#SBATCH --error=logs/train-%j.err
# Train D2-Omni on one node with four GPUs of at least 48 GB each. Submit from the
# repository root after: mkdir -p logs
#   sbatch scripts/av_dataset/orcd_train.sbatch                 # short test, 8 updates
#   sbatch scripts/av_dataset/orcd_train.sbatch data/processed/mix-v2-train-config.json
# The short test uses only the step-9,000 release and checks that the trainer runs here.
# The partition is mit_preemptable because mit_normal_gpu allows two GPUs per user and the
# trainer needs four; mit_preemptable allows four. A preempted or timed-out run continues
# from its last checkpoint when submitted again.
# A run saves a checkpoint every 250 updates and five minutes before the time limit;
# submit the same command again to continue it. For other GPUs, override the request,
# e.g. sbatch --gpus=h100:4 ...
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
module load miniforge
source activate "${D2_OMNI_ENV:-$PWD/.venv}"
export HF_HOME="$PWD/.cache/huggingface-download"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export NCCL_SOCKET_NTHREADS=2 NCCL_NSOCKS_PERTHREAD=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
srun --kill-on-bad-exit=1 python -u -m torch.distributed.run \
  --standalone --nnodes=1 --nproc-per-node=4 \
  --module scripts.train_omni --config "${1:-configs/train-orcd-test.json}"
