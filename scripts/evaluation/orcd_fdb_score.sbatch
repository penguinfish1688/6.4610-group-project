#!/usr/bin/env bash
#SBATCH --job-name=d2-fdb-score
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/fdb-score-%j.out
#SBATCH --error=logs/fdb-score-%j.err
# Transcribe one Full-Duplex-Bench run with the official ASR script, then score it.
#   sbatch scripts/evaluation/orcd_fdb_score.sbatch runs/fdb-mixv2
#   TRANSCRIBE=0 sbatch ...   # reuse the transcripts already in the run folder
# Runs on CPUs: the GPU queue is often hours long and Parakeet transcribes a task in minutes.
# The three tasks are transcribed in parallel, 8 threads each.
# FDB_HOME holds the official repository (official/), at commit 3e799c4, and a conda
# Python 3.12 environment (asr/) built from model/backbone/benchmarks/fdb/asr-requirements.txt
# plus silero-vad and "pyarrow<20" (newer pyarrow needs NumPy 2; NeMo pins 1.26).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
run=$(realpath "${1:?run folder}")
fdb=${FDB_HOME:-$HOME/orcd/scratch/fdb}
asr="$fdb/asr/bin/python"
official="$fdb/official/v1_v1.5"
export HF_HOME="$fdb/hf" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
# The official asr.py moves the model to the GPU; on a CPU node that call does nothing.
# NeMo also stops on an empty word when it builds segment timestamps (seen on one of D2's
# outputs); drop empty words there. Word timestamps, which FDB scores, are unchanged.
on_any_device='import runpy, sys, torch
from nemo.collections.asr.parts.submodules.rnnt_decoding import AbstractRNNTDecoding
segments = AbstractRNNTDecoding._get_segment_offsets
AbstractRNNTDecoding._get_segment_offsets = staticmethod(
    lambda offsets, *args, **kwargs: segments([o for o in offsets if o["word"]], *args, **kwargs))
if not torch.cuda.is_available():
    from nemo.core.classes.modelPT import ModelPT  # NeMo models override cuda() themselves.
    torch.nn.Module.cuda = ModelPT.cuda = lambda self, *args, **kwargs: self
sys.argv = [sys.argv[1]] + sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")'
if [ "${TRANSCRIBE:-1}" = 1 ]; then
  jobs=()
  for task in synthetic_user_interruption synthetic_pause_handling icc_backchannel; do
    [ -d "$run/$task" ] || continue
    mode=default
    [ "$task" = synthetic_user_interruption ] && mode=user_interruption
    "$asr" -c "$on_any_device" "$official/get_transcript/asr.py" \
      --root_dir "$run/$task" --task "$mode" > "$run/asr-$task.log" 2>&1 &
    jobs+=($!)
  done
  for job in "${jobs[@]}"; do wait "$job"; done
fi
for task in "$run"/*/; do
  echo "$(basename "$task"): $(ls "$task"*/output.wav 2>/dev/null | wc -l) outputs," \
    "$(ls "$task"*/output.json 2>/dev/null | wc -l) transcripts"
done
if [ -d "$run/icc_backchannel" ]; then
  # torchaudio.load needs torchcodec, which this environment lacks; read with soundfile.
  (cd "$official/evaluation" && "$asr" -c 'import sys, soundfile, torch, torchaudio
def load(path, *args, **kwargs):
    wave, rate = soundfile.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(wave.T.copy()), rate
torchaudio.load = load
from eval_backchannel import eval_backchannel
eval_backchannel(sys.argv[1])' "$run/icc_backchannel") | tee "$run/backchannel-scores.txt"
fi
module load miniforge
source activate "${D2_OMNI_ENV:-$PWD/.venv}"
python -m scripts.evaluation.fdb score --output "$run"
