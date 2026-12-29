# RCProb experiments

Protocol, code, datasets and summarized results of the experiments of the RCProb paper
(probabilistic rule extraction from tree ensembles). The experiments use rulecosi 0.1.0, the package
of this repository, and the protocol in protocol/protocol.yaml, with one Slurm job per dataset,
ensemble, repeat and fold.

## Results

- results/summary/: one row per fit, per measure and per rule, collected from the run
  (final_fits.csv, metrics_long.csv.gz, rule_level.csv.gz, rc_search_fits.csv.gz, step_summary.csv,
  job_summary.csv), and the reliability bins.
- results/analysis/: the dataset-level and fold-level tables, the four families of tests
  (family1 to family4) and selected_configs.csv, the hyperparameter configuration selected in each fold.

The scripts in analysis/ generate the tables and numbers of the paper from these two folders,
for example

    python analysis/make_tables.py results/summary results/analysis <output folder>

The archive with the raw output of every fit (638 MB) is not in the repository.

## Running on a Slurm cluster

From this folder, on a login node, first the pilot:

    bash hpc/run_all.sh pilot

It runs repeat 1, fold 1 of wisconsin, glass, magic, adult and MiniBooNE with every method (the same jobs
as in the full run, so they are not repeated later). When the log says ALL JOBS FINISHED, check
`<results>/PIPELINE.log` and `<results>/STATUS.txt`. Then the full run:

    bash hpc/run_all.sh

The full run reuses every finished pilot job, reruns the pilot's fits that failed on a limit raised since,
and submits the rest, longest jobs first.

The experiments of the paper were run on an HPC cluster with Slurm. The first time the script asks for the
Slurm account, the partition and the QOS of your cluster (use a CPU partition that is not preempted, with
identical nodes so that run times are comparable) and where to keep the results (default
`$SCRATCH/rcprob-results`, or `$HOME/rcprob-results` when SCRATCH is not set), and stores the answers in
hpc/site.env; hpc/site.env.example shows the format. The scripts assume a QOS that accepts at most
1000 submitted jobs per user, so a watcher job runs every hour and keeps the queue topped up to 900 with the
unfinished jobs whose ensembles are already done. Then it builds the
container, checks the data and the code, and submits all jobs. Jobs that hit the wall time are requeued and
resume where they stopped; after every round a watcher job resubmits what is not finished. Nothing else has
to be done by hand.

    bash hpc/run_all.sh status     # progress
    bash hpc/run_all.sh            # after any stop: continues, never repeats finished work

The log is `<results>/PIPELINE.log`. When it ends with ALL JOBS FINISHED, the results are packed into
`rcprob-results-<date>.tar.gz` next to the results folder. Download it: scratch is not backed up and files
not accessed for 60 days are removed. If the log ends with STOPPED, the line says why.

Failures, limits, manual repairs and what stops a job: hpc/FAILURES.md.

## Layout

- protocol/protocol.yaml: datasets, validation, search spaces, limits, job groups
- rcprob_exp/: runner (fits run in a watched child process; each fit is checkpointed)
- hpc/: run_all.sh, Slurm scripts, container definition (hpc/container/rcprob.def)
- reference/: small fixed experiment used to check whether a code change alters results
- vendor/: rulecosi 0.1.0 wheel and the R sources of inTrees 1.4, sirus 0.3.3 and RRF 1.9.4.1,
  installed in the container
- rcprob_exp/r/: the R bridges for inTrees and SIRUS; rcprob_exp/defragTrees.py is the upstream
  DefragTrees file (MIT licence) with two marked compatibility patches
- data/: one CSV per dataset, class in the last column (PROVENANCE.md gives sources)
- tests/: fault-injection tests and reproduction checks of the external methods
  (`python -m pytest tests`)

## Methods and job groups

| group | method | trained on | calibrated |
|---|---|---|---|
| ensemble_full, ensemble_two_thirds | RF or GBM, grid search | full training fold, or its 2/3 | |
| rc_raw | RC+ / RCProb, four search arms | full | |
| rc_cal | RC+ / RCProb, exact and hybrid | 2/3 | temperature, Venn-Abers |
| dt | decision tree | full and 2/3 | temperature |
| intrees | inTrees (R) on the shared ensemble | full and 2/3 | temperature |
| defrag | DefragTrees on the shared ensemble | full and 2/3 | temperature |
| va_extractor | tree on the ensemble's predictions | 2/3 | Venn-Abers |
| sirus | SIRUS (R), its own forest, binary datasets | full | |
