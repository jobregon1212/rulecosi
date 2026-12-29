#!/bin/bash
# Submit the watcher for check $1, to start WATCH_MINUTES from now.
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
ID=$(cd "$REPO" && sbatch --parsable "${SB[@]}" --begin "now+${WATCH_MINUTES:-60}minutes" --chdir "$REPO" \
     --output "$RCPROB_RESULTS/logs/watch_%j.out" --export=ALL,ROUND=$1 hpc/slurm/watch.sbatch)
log "watcher check $1 scheduled in ${WATCH_MINUTES:-60} min ($ID)"
