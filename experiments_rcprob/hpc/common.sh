# Shared by the scripts in hpc/. Reads hpc/site.env and defines PYRUN, which runs
# python inside the container when RCPROB_SIF is set.
set -u
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SITE_ENV=${SITE_ENV:-$REPO/hpc/site.env}
[ -f "$SITE_ENV" ] || { echo "no $SITE_ENV; run hpc/run_all.sh first"; exit 2; }
source "$SITE_ENV"
export RCPROB_DATA RCPROB_RESULTS RCPROB_PROTOCOL
export RCPROB_MANIFEST=${RCPROB_MANIFEST:-$RCPROB_RESULTS/manifest.jsonl}
export RCPROB_REFERENCE=${RCPROB_REFERENCE:-$RCPROB_RESULTS/REFERENCE_cluster.json}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
LOG=$RCPROB_RESULTS/PIPELINE.log

log () { mkdir -p "$RCPROB_RESULTS"; echo "$(date '+%F %T')  $*" | tee -a "$LOG"; }

if [ -n "${RCPROB_SIF:-}" ]; then
  command -v apptainer >/dev/null 2>&1 || module load apptainer 2>/dev/null || true
  PYRUN="apptainer exec --cleanenv --pwd $REPO \
    --env RCPROB_DATA=$RCPROB_DATA,RCPROB_REFERENCE=$RCPROB_REFERENCE,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,PYTHONHASHSEED=0,PYTHONPATH=$REPO \
    --bind $REPO,$RCPROB_DATA,$RCPROB_RESULTS $RCPROB_SIF python"
else
  export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
  PYRUN=python
fi
EXP () { (cd "$REPO" && $PYRUN -W ignore -m rcprob_exp "$@" --protocol "$RCPROB_PROTOCOL"); }

SB=(--account "$SBATCH_ACCOUNT" --partition "$SBATCH_PARTITION")
[ -n "${SBATCH_QOS:-}" ] && SB+=(--qos "$SBATCH_QOS")
