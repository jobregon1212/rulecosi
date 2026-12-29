#!/bin/bash
#SBATCH --job-name=rcprob-pipeline
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
# Checks data and code, writes the manifest, submits the jobs and the watcher.
source "$SLURM_SUBMIT_DIR/hpc/common.sh"
log "pipeline start (job ${SLURM_JOB_ID:-local})"
rm -f "$RCPROB_RESULTS/.progress_prev"
if ! EXP check-data > "$RCPROB_RESULTS/DATA_CHECK.txt" 2>&1; then
  log "STOPPED: data check failed, see DATA_CHECK.txt"; exit 1
fi
if [ ! -f "$RCPROB_REFERENCE" ]; then
  EXP reference --save >> "$LOG" 2>&1 || { log "STOPPED: reference run failed"; exit 1; }
  log "reference saved for this cluster"
else
  if ! EXP reference --check >> "$LOG" 2>&1; then
    log "STOPPED: the code changes results without a raised method version (see above)"; exit 1
  fi
fi
if [ -n "${PILOT_DATASETS:-}" ]; then
  log "pilot: repeat 1 fold 1 of $PILOT_DATASETS (the same jobs as in the full run; they are kept)"
  EXP manifest --out "$RCPROB_MANIFEST" --first-fold --datasets $PILOT_DATASETS >> "$LOG" 2>&1
else
  EXP manifest --out "$RCPROB_MANIFEST" >> "$LOG" 2>&1
fi
OUT=$(bash "$REPO/hpc/slurm/submit.sh") || { log "STOPPED: submission failed: $OUT"; exit 1; }
echo "$OUT" >> "$LOG"
bash "$REPO/hpc/slurm/next_watch.sh" 1
