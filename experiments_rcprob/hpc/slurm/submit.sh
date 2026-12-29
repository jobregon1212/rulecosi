#!/bin/bash
# Rolling submission: keeps at most MAX_QUEUED rcprob jobs in the queue (each
# QOS allows 1000 submitted jobs per user). Submits unfinished rows whose
# ensembles are done, ensembles first, as job arrays; records each array's
# offset in <results>/.submitted so queued tasks map back to manifest rows.
# Prints a summary line and, last, SUBMITTED=<n>.
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
mkdir -p "$RCPROB_RESULTS/logs"
MAP=$RCPROB_RESULTS/.submitted; touch "$MAP"
ACTIVE=$RCPROB_RESULTS/.active

# manifest indices queued or running now
squeue -h -r -u "$USER" -n rcprob-job -o "%F %K" 2>/dev/null \
  | awk 'NR==FNR {off[$1]=$2; next} ($1 in off) && $2 ~ /^[0-9]+$/ {print off[$1]+$2}' "$MAP" - > "$ACTIVE" || true
QUEUED=$(squeue -h -r -u "$USER" 2>/dev/null | wc -l)
BUDGET=$(( ${MAX_QUEUED:-900} - QUEUED ))
[ "$BUDGET" -lt 0 ] && BUDGET=0

N=0
while read -r group mem ranges; do
  [ -z "$ranges" ] && continue
  ARGS=("${SB[@]}")
  if [[ $group == ensemble_* ]] && [ -n "${ENSEMBLE_PARTITION:-}" ]; then
    ARGS=(--account "${ENSEMBLE_ACCOUNT:-$SBATCH_ACCOUNT}" --partition "$ENSEMBLE_PARTITION")
    [ -n "${ENSEMBLE_QOS:-}" ] && ARGS+=(--qos "$ENSEMBLE_QOS")
  fi
  for chunk in $(cd "$REPO" && $PYRUN -m rcprob_exp.chunks "$ranges" "${MAX_ARRAY_SIZE:-1000}"); do
    off=${chunk%%:*}; arr=${chunk#*:}
    id=$(cd "$REPO" && sbatch --parsable "${ARGS[@]}" --time "${JOB_TIME:-24:00:00}" --mem "$mem" --chdir "$REPO" \
         --output "$RCPROB_RESULTS/logs/%A_%a.out" --export=ALL,OFFSET=$off --array="$arr" \
         hpc/slurm/job.sbatch)
    echo "${id%%;*} $off" >> "$MAP"
    k=$(cd "$REPO" && $PYRUN -c "import sys; print(sum(int(b)-int(a)+1 for a,_,b in (p.partition('-') if '-' in p else (p,'',p) for p in sys.argv[1].split(','))))" "$arr")
    N=$((N + k))
  done
  echo "$group ($mem): $ranges"
done < <(EXP plan --manifest "$RCPROB_MANIFEST" --results "$RCPROB_RESULTS" --active "$ACTIVE" --budget "$BUDGET" \
           --big "${BIG_DATASETS:-miniboone adult}" --mem "${JOB_MEM:-20G}" --mem-big "${BIG_JOB_MEM:-40G}")
echo "queued before: $QUEUED, submitted now: $N"
echo "SUBMITTED=$N"
