#!/bin/bash
#SBATCH --job-name=rcprob-watch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
# Runs every WATCH_MINUTES: records the status, tops the queue up to
# MAX_QUEUED with unfinished jobs whose ensembles are done, and schedules the
# next check. Stops when everything is finished, when jobs are blocked, or
# when nothing is queued and nothing can be submitted.
source "$SLURM_SUBMIT_DIR/hpc/common.sh"
ROUND=${ROUND:-1}
EXP status --manifest "$RCPROB_MANIFEST" --results "$RCPROB_RESULTS" > "$RCPROB_RESULTS/STATUS.txt" 2>&1
log "check $ROUND: $(grep -E '^(settled fits|jobs to)' "$RCPROB_RESULTS/STATUS.txt" | tr '\n' ' ')"
if grep -q '^blocked:' "$RCPROB_RESULTS/STATUS.txt"; then
  log "STOPPED: blocked jobs (a change that alters results was made after they started); see STATUS.txt and hpc/FAILURES.md"
  exit 0
fi
OUT=$(bash "$REPO/hpc/slurm/submit.sh") || { log "STOPPED: submission failed: $OUT"; exit 1; }
echo "$OUT" >> "$LOG"
SUB=$(echo "$OUT" | sed -n 's/^SUBMITTED=//p')
ACT=$(wc -l < "$RCPROB_RESULTS/.active")
TODO=$(EXP resubmit --manifest "$RCPROB_MANIFEST" --results "$RCPROB_RESULTS" 2>/dev/null)
if [ -z "$TODO" ] && [ "$ACT" -eq 0 ] && [ "${SUB:-0}" -eq 0 ]; then
  log "ALL JOBS FINISHED"
  ARCHIVE=$(dirname "$RCPROB_RESULTS")/rcprob-results-$(date +%Y%m%d).tar.gz
  tar --exclude='*.pkl' --exclude='lock.json' -czf "$ARCHIVE" -C "$(dirname "$RCPROB_RESULTS")" "$(basename "$RCPROB_RESULTS")"
  log "archive written: $ARCHIVE (download it; scratch is not backed up and files not accessed for 60 days are removed)"
  exit 0
fi
if [ "$ACT" -eq 0 ] && [ "${SUB:-0}" -eq 0 ]; then
  log "STOPPED: unfinished jobs but none queued and none can be submitted: $TODO; see STATUS.txt"
  exit 0
fi
if [ "$ROUND" -ge "${MAX_ROUNDS:-2000}" ]; then
  log "STOPPED: check limit reached"; exit 0
fi
bash "$REPO/hpc/slurm/next_watch.sh" $((ROUND + 1))
