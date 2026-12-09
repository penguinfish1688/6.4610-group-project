#!/usr/bin/env bash
#SBATCH --job-name=d2-fdb-score
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --gpus=l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/fdb-score-%j.out
#SBATCH --error=logs/fdb-score-%j.err
# Transcribe one Full-Duplex-Bench run with the official ASR script, then score it.
#   sbatch scripts/evaluation/orcd_fdb_score.sbatch runs/fdb-mixv2
# FDB_HOME holds the official repository (official/), at commit 3e799c4, and a conda
# Python 3.12 environment (asr/) built from model/backbone/benchmarks/fdb/asr-requirements.txt
# plus silero-vad and "pyarrow<20" (newer pyarrow needs NumPy 2; NeMo pins 1.26).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
run=$(realpath "${1:?run folder}")
fdb=${FDB_HOME:-$HOME/orcd/scratch/fdb}
asr="$fdb/asr/bin/python"
official="$fdb/official/v1_v1.5"
export HF_HOME="$fdb/hf" PYTHONUNBUFFERED=1
for task in synthetic_user_interruption synthetic_pause_handling icc_backchannel; do
  [ -d "$run/$task" ] || continue
  mode=default
  [ "$task" = synthetic_user_interruption ] && mode=user_interruption
  "$asr" "$official/get_transcript/asr.py" --root_dir "$run/$task" --task "$mode"
done
if [ -d "$run/icc_backchannel" ]; then
  (cd "$official/evaluation" && "$asr" -c \
    "import sys; from eval_backchannel import eval_backchannel; eval_backchannel(sys.argv[1])" \
    "$run/icc_backchannel") | tee "$run/backchannel-scores.txt"
fi
module load miniforge
source activate "${D2_OMNI_ENV:-$PWD/.venv}"
python -m scripts.evaluation.fdb score --output "$run"
