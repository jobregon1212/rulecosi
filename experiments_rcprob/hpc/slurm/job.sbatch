#!/bin/bash
#SBATCH --job-name=rcprob-job
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=20G
#SBATCH --time=24:00:00          # overridden by JOB_TIME in site.env
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
#
# One array task = one manifest row = one job folder in the results.
# Memory: 16 GB per fit (watched by the runner) plus headroom for the parent.
# Five minutes before the wall time Slurm sends USR1; the runner stops the
# current fit, marks it interrupted (not a failure) and exits 99; this script
# then requeues the task, which resumes at that fit.
source "$SLURM_SUBMIT_DIR/hpc/common.sh"
INDEX=$(( ${OFFSET:-0} + SLURM_ARRAY_TASK_ID ))

(cd "$REPO" && exec $PYRUN -W ignore -m rcprob_exp run --protocol "$RCPROB_PROTOCOL" \
    --manifest "$RCPROB_MANIFEST" --results "$RCPROB_RESULTS" --index "$INDEX") &
PID=$!
trap 'kill -USR1 $PID 2>/dev/null' USR1 TERM
while kill -0 $PID 2>/dev/null; do wait $PID; done
wait $PID; CODE=$?
echo "index=$INDEX exit=$CODE restart=${SLURM_RESTART_COUNT:-0} host=$(hostname) $(date -Is)"

case $CODE in
  0)  ;;                                    # finished (results may include failed fits)
  3)  echo "job folder locked by another run; not requeued" ;;
  4)  echo "blocked: a change that can alter this job's results was made after it started; see status" ;;
  75) echo "ensemble not finished yet; the watcher resubmits it" ;;
  99) if [ "${SLURM_RESTART_COUNT:-0}" -lt "${MAX_REQUEUES:-10}" ]; then
        scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
      else
        echo "requeue limit reached; the watcher resubmits it"
      fi ;;
  *)  echo "unexpected exit; see results/<job>/events.log" ;;
esac
exit 0
