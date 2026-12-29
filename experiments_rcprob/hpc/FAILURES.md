# What happens when a job fails, and how to restart it

Every job (one manifest row) works in its own folder, `results/<group>/<dataset>/<ensemble>/r<rep>f<fold>/`.
The folder holds `state.json` (status of every fit, written atomically), one result file per finished fit,
`events.log` (everything that happened, append only) and `lock.json` while a process works on it.
A finished fit is never recomputed. Every manual repair is written to `results/AMENDMENTS.log`.

## Automatic handling

| Event | What the runner does | Recorded as |
|---|---|---|
| A search fit exceeds 600 s or 16 GB (final fits: 3600 s or 32 GB; ensemble fits: 7200 s) | kills the fit, moves to the next one | failed, `timeout` or `memory`; reported as did-not-finish; rerun automatically only if the protocol's limit for that fit is later raised |
| The kernel or Slurm kills a fit, or the R process it started, with SIGKILL (a spike above the job memory between two 0.2 s checks) | same as above | failed, `memory` |
| A fit raises an exception | moves on | failed, `error`, traceback in state.json |
| Wall time approaching (Slurm sends USR1 300 s before) | stops the current fit, marks it interrupted, exits 99; job.sbatch requeues the task | not a failure; the fit restarts from scratch on the next run |
| Slurm cancels the job, preemption (SIGTERM) | same as above | not a failure |
| The whole job is killed without warning (node failure, job-level out of memory) | on the next run the fit still marked `running` counts as one crash attempt and is rerun | after 2 attempts: failed, `crash` |
| Another process holds the folder | exits 3, nothing touched | |
| Lock left by a dead process | taken over at once (same host, dead pid, or same Slurm job after requeue); otherwise after 10 min without heartbeat | `lock_takeover` in events.log |
| Rule job starts before its ensemble job is finished | exits 75, nothing touched | resubmit later |
| A change that can alter this job's results, made while the job was unfinished (see below) | refuses to run (exit 4) | `status` lists it as blocked |

All randomness comes from seeds derived from the job identity, so a rerun of any fit gives the same result
(tested: interrupted and killed jobs resume to the same results as an uninterrupted run).

## What stops a job, and what never does

Nothing restarts from scratch by itself. A job continues from its last finished fit unless one of these changed
since it started:

1. A protocol entry the job reads (versions.design_view): base seed, number of outer and inner folds, calibration
   fraction (jobs on the 2/3 partition), ensemble grid, selection criteria, its group's settings, its own search
   spaces and n_configs, its arms and probability kinds.
2. The version of a method it depends on (versions.METHOD_VERSIONS: data, metrics, ensemble, calibration, rc, dt).

Such a job stops with exit 4 and `status` lists it as blocked, naming the change. Restart it with `supersede-job`,
or undo the change. Finished jobs are never stopped: `status` lists them as done_earlier with the change, and
you decide whether to rerun them.

Never stopping anything: limits, the dataset list, the number of repeats, other groups and other methods' spaces,
comments, Slurm settings, and code changes that do not alter results. Every fit records the limits it ran under
and the code it ran with (hash of this repository's modules, hash and version of rulecosi).

Method versions are raised by hand, and the reference check says when:

    python -m rcprob_exp reference --check     # after any code change, before submitting
    python -m rcprob_exp reference --save      # after raising a version

`--check` reruns a small fixed experiment (wisconsin and glass, repeat 1 fold 1, both ensembles, every group,
about 1 minute) and compares all outputs with reference/REFERENCE.json, ignoring times, memory and code traces.
Identical outputs: nothing to do. Different outputs: it lists the groups that differ and the methods they depend
on, and fails until the version of the changed method is raised (versions.py, with a line in VERSION_HISTORY).
Run it on the cluster, inside the container, since floating-point results can differ between machines. It
covers the code paths these two datasets exercise; a change that only touches another dataset (e.g. a loader)
needs a judgement.

## Manual restart

    python -m rcprob_exp status   --manifest M --results R          # counts per group, failed fits by reason
    hpc/slurm/submit.sh                                              # submits every row not finished, ensembles first
    hpc/slurm/submit.sh rc_raw                                       # one group only

Submission is rolling: every WATCH_MINUTES the watcher counts the jobs in the queue, and submits unfinished
rows (ensembles first, rule jobs once their ensembles are done) up to MAX_QUEUED, skipping rows already queued
(<results>/.submitted maps Slurm array tasks back to manifest rows). A task that disappeared from the queue without
finishing (node failure, preemption past the requeue limit) is simply submitted again at the next check; partial
jobs continue from their last finished fit. ENSEMBLE_PARTITION in site.env sends the ensemble jobs to another
partition if more capacity is needed.

Repairs (each one needs `--reason`, which goes into AMENDMENTS.log):

    python -m rcprob_exp reset-step    --results R --job NAME --step KEY --reason TEXT
        # reruns one failed fit, e.g. a crash caused by a node failure. Refuses a finished step unless --force.
    python -m rcprob_exp release-lock  --results R --job NAME --reason TEXT
        # removes a lock you know is stale (the runner usually does this itself).
    python -m rcprob_exp supersede-job --results R --job NAME --reason TEXT [--cascade]
        # moves the whole job folder to results/_superseded/<time>/ and lets it run again from scratch.

Resetting an ensemble job whose rule jobs already ran is refused: those rule jobs would keep results from the old
ensemble. With `--cascade` the dependent rule jobs are moved to `_superseded` as well and rerun.

## Special cases: more time or memory for some fits

Limits are execution settings, not part of the design: they are left out of the protocol hash, and every fit stores
the limits it ran under (`limits` in state.json). To give some fits more time or memory:

    python -m rcprob_exp override-limits --results R --job NAME [--steps GLOB ...] \
        [--fit-seconds S] [--ensemble-fit-seconds S] [--memory-gb G] --reason TEXT [--cascade]

    # e.g. the exact arm on one MiniBooNE fold, all its HPO fits, 30 minutes:
    python -m rcprob_exp override-limits --results R --job rc_raw/miniboone/GBM/r1f3 \
        --steps 'hpo/exact/*' 'stage2/exact/*' 'final/exact' --fit-seconds 1800 --reason "..."

The override is appended to results/LIMIT_OVERRIDES.jsonl and AMENDMENTS.log. Failed fits of that job matching the
steps (timeout, memory, crash) are reopened; finished fits and other failures are not touched. Then resubmit the job
(`submit.sh` picks it up; ask Slurm for more memory or time for that task if the new limit needs it).
`status` counts fits run under overridden limits, so they can be reported. On an ensemble job used by rule jobs,
`--cascade` is required, because a grid point that now finishes can change the selected ensemble.

Changing a value in the `limits` section of protocol.yaml applies to every fit that has not run yet, without a
restart; the value used is stored with each fit.

## Raising a limit in protocol.yaml

Limits are outside the design hash. When a limit is raised, every fit that failed on the lower limit (time or
memory, as recorded with the fit) is reopened automatically the next time its job runs, and logged as
`step_reopened` in the job's events.log; finished jobs with such fits show as partial in `status` and are
resubmitted by the watcher. Nothing else in the job is recomputed. Amendment 2026-11-03: final fits got their
own limits (final_fit_seconds 3600, final_fit_memory_gb 32), because the pilot showed configurations that fit
the search limits on the inner folds failing on the whole training fold (1.5 times the rows).

## Job memory

Jobs on the datasets in BIG_DATASETS (default "miniboone adult", except their ensemble jobs) request
BIG_JOB_MEM (default 40G), the others JOB_MEM (default 20G): the fit limit plus room for the job's own process.
