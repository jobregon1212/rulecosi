#!/bin/bash
#SBATCH --job-name=rcprob-build
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
# Builds the container in user space (Apptainer >= 1.2.5).
source "$SLURM_SUBMIT_DIR/hpc/common.sh"
set -e
module load apptainer 2>/dev/null || true
unset APPTAINER_BINDPATH
export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$(dirname "$RCPROB_SIF")/.apptainer-cache}
export APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-${TMPDIR:-/tmp}}
mkdir -p "$APPTAINER_CACHEDIR" "$(dirname "$RCPROB_SIF")"
log "building container $RCPROB_SIF"
cd "$REPO"
apptainer build --force "$RCPROB_SIF.partial" hpc/container/rcprob.def
mv "$RCPROB_SIF.partial" "$RCPROB_SIF"
log "container built"
