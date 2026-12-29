#!/bin/bash
# The only script to run on the cluster, from the repository folder on a login node:
#
#     bash hpc/run_all.sh pilot      first: a pilot (repeat 1 fold 1 of five datasets)
#     bash hpc/run_all.sh            the full run; start, or continue after anything stopped
#     bash hpc/run_all.sh status     progress so far
#
# First run: asks for the Slurm account, partition and QOS of your cluster
# and writes hpc/site.env. Then it submits, in order:
#   1. a job that builds the container (only if it does not exist yet),
#   2. a job that checks the data, runs the reference check, writes the
#      manifest and submits all experiment jobs,
#   3. watcher jobs that run after each round, resubmit whatever is not
#      finished, and at the end pack the results into one archive.
# Everything is logged to <results>/PIPELINE.log. Running this script again
# never repeats finished work.
set -u
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
SITE_ENV=$REPO/hpc/site.env

if [ ! -f "$SITE_ENV" ]; then
  echo "First run: Slurm settings (stored in hpc/site.env, which is not shared)."
  echo "Use a CPU partition that is not preempted, with identical nodes so that run times are comparable."
  read -rp "Slurm account: " ACC
  read -rp "Slurm partition: " PART
  read -rp "QOS (empty if none): " QOS
  SCR=${SCRATCH:-$HOME}
  read -rp "Results folder [$SCR/rcprob-results]: " RES; RES=${RES:-$SCR/rcprob-results}
  read -rp "Data folder [$REPO/data]: " DAT; DAT=${DAT:-$REPO/data}
  MAXA=$(scontrol show config 2>/dev/null | awk '/^MaxArraySize/ {print $3}')
  cat > "$SITE_ENV" <<CONF
SBATCH_ACCOUNT=$ACC
SBATCH_PARTITION=$PART
SBATCH_QOS=$QOS
# optional: a second partition for the ensemble jobs only (empty = same as above)
ENSEMBLE_PARTITION=
ENSEMBLE_QOS=
ENSEMBLE_ACCOUNT=
RCPROB_SIF=$(dirname "$RES")/rcprob.sif
RCPROB_DATA=$DAT
RCPROB_RESULTS=$RES
RCPROB_PROTOCOL=protocol/protocol.yaml
JOB_TIME=24:00:00
MAX_ARRAY_SIZE=$(( ${MAXA:-1001} - 1 ))
MAX_QUEUED=900
WATCH_MINUTES=60
MAX_REQUEUES=10
MAX_ROUNDS=2000
CONF
  echo "written $SITE_ENV"
fi
if [ "${1:-}" = "pilot" ]; then
  # wisconsin (small), glass (multiclass), magic and adult (medium), miniboone (largest)
  export PILOT_DATASETS=${PILOT_DATASETS:-"wisconsin glass magic adult miniboone"}
  export RCPROB_MANIFEST=$(sed -n 's/^RCPROB_RESULTS=//p' "$SITE_ENV")/manifest_pilot.jsonl
fi
source "$REPO/hpc/common.sh"
mkdir -p "$RCPROB_RESULTS/logs"

if [ "${1:-}" = "status" ]; then
  squeue -u "$USER" -o '%.12i %.20j %.8T %.10M %R' 2>/dev/null | grep -E 'JOBID|rcprob' || true
  tail -5 "$LOG" 2>/dev/null
  # the manifest in use: the most recent one (pilot or full run)
  M=$(ls -t "$RCPROB_RESULTS"/manifest*.jsonl 2>/dev/null | head -1)
  [ -n "$M" ] && { [ -z "${RCPROB_SIF:-}" ] || [ -f "$RCPROB_SIF" ]; } && \
    { echo "--- jobs by group ($(basename "$M"))"; EXP status --manifest "$M" --results "$RCPROB_RESULTS" 2>&1; }
  exit 0
fi

if squeue -u "$USER" -h -o '%j' 2>/dev/null | grep -q '^rcprob-'; then
  echo "rcprob jobs are already queued or running; nothing submitted."
  echo "Progress: bash hpc/run_all.sh status    Log: $LOG"
  exit 0
fi
[ -d "$RCPROB_DATA" ] || { echo "data folder $RCPROB_DATA not found"; exit 1; }

DEP=()
if [ -n "${RCPROB_SIF:-}" ] && [ ! -f "$RCPROB_SIF" ]; then
  BID=$(sbatch --parsable "${SB[@]}" --chdir "$REPO" --output "$RCPROB_RESULTS/logs/build_%j.out" hpc/slurm/build.sbatch)
  log "container build submitted ($BID)"
  DEP=(--dependency "afterok:$BID")
fi
PID=$(sbatch --parsable "${SB[@]}" "${DEP[@]}" --chdir "$REPO" --output "$RCPROB_RESULTS/logs/pipeline_%j.out" hpc/slurm/pipeline.sbatch)
log "pipeline submitted ($PID)"
echo
echo "Submitted. Everything else runs by itself."
echo "  progress:  bash hpc/run_all.sh status"
echo "  log:       $LOG"
echo "  results:   $RCPROB_RESULTS"
echo "If PIPELINE.log ends with STOPPED, see hpc/FAILURES.md; after a fix, run this script again."
[ "${1:-}" = "pilot" ] && echo "After the pilot ends (ALL JOBS FINISHED in the log), check PIPELINE.log and STATUS.txt before the full run."
