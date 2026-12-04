#!/usr/bin/env bash
# Build the training data with parallel CPU jobs, for when the GPU queue is slow.
# Run from the repository root after orcd_download.sh and "orcd_build.sh setup":
#   bash scripts/av_dataset/orcd_build_cpu.sh
# It submits four stages, each waiting for the one before: speech synthesis (parallel),
# the media check, the tensor build (parallel), and the final merge. Preempted jobs are
# put back in the queue and continue where they stopped. Settings (optional):
#   SHARDS=16                   parallel jobs in the two parallel stages
#   PARTITION=mit_preemptable   Slurm partition
# Settings of orcd_build.sh (OUT, BUILT, MIX, ...) are passed on to the jobs.
set -euo pipefail
SHARDS="${SHARDS:-16}"
PARTITION="${PARTITION:-mit_preemptable}"
STAGES=scripts/av_dataset/orcd_build.sh
mkdir -p logs
submit() {  # Prints the new job's ID.
  sbatch --parsable --partition="$PARTITION" --requeue --export="ALL,DEVICE=cpu,SHARDS=$SHARDS" "$@"
}
speech=$(submit --job-name=d2-speech --array="0-$((SHARDS - 1))" --cpus-per-task=4 --mem=12G \
  --time=06:00:00 "$STAGES" synthesize)
check=$(submit --job-name=d2-check --dependency="afterok:$speech" --cpus-per-task=8 --mem=24G \
  --time=03:00:00 "$STAGES" check)
build=$(submit --job-name=d2-build --dependency="afterok:$check" --array="0-$((SHARDS - 1))" \
  --cpus-per-task=8 --mem=24G --time=06:00:00 "$STAGES" build)
# The last stage builds whatever a failed build job left, so it runs after them regardless.
finish=$(submit --job-name=d2-finish --dependency="afterany:$build" --cpus-per-task=8 --mem=24G \
  --time=04:00:00 "$STAGES" finish)
echo "Submitted: speech $speech, check $check, build $build, finish $finish"
echo "Watch with: squeue -u \$USER -n d2-speech,d2-check,d2-build,d2-finish"
