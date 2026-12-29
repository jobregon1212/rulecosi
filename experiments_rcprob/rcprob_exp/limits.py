"""Per-job changes of the execution limits, kept out of the protocol hash.

Overrides live in results/LIMIT_OVERRIDES.jsonl, one JSON object per line,
written only by `python -m rcprob_exp override-limits` (which also writes
AMENDMENTS.log). Fields: time, job, steps (glob patterns, or null for every
step of the job), any of fit_seconds, ensemble_fit_seconds, fit_memory_gb,
and reason. When several entries match a step, the latest wins per field."""
import fnmatch
import json
from pathlib import Path

FIELDS = ('fit_seconds', 'ensemble_fit_seconds', 'fit_memory_gb',
          'final_fit_seconds', 'final_fit_memory_gb')


def overrides_path(results):
    return Path(results) / 'LIMIT_OVERRIDES.jsonl'


def read_overrides(results, job):
    path = overrides_path(results)
    if not path.exists():
        return []
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return [r for r in rows if r['job'] == job]


def step_matches(entry, key):
    return entry.get('steps') is None or any(fnmatch.fnmatchcase(key, p) for p in entry['steps'])


def limits_for(base, entries, key):
    """Effective limits for one step and the override entries applied."""
    out, used = {f: base[f] for f in FIELDS if f in base}, []
    for e in entries:
        if step_matches(e, key):
            changed = {f: e[f] for f in FIELDS if e.get(f) is not None}
            if changed:
                out.update(changed)
                used.append(e['time'])
    return out, used


def step_limits(base, entries, group, key, scale=1.0):
    """(seconds, memory_gb, overrides used) for one step. Ensemble jobs use
    ensemble_fit_seconds and fit_memory_gb for every step. In the other jobs,
    final fits (keys final/...) use final_fit_seconds and final_fit_memory_gb
    when the protocol defines them (amendment 2026-11-03: a final fit has 1.5
    times the rows of a search fit); search and stage-2 fits use fit_seconds
    and fit_memory_gb. scale multiplies the time (stage 2 scales it with the
    number of (tau, n0) pairs)."""
    eff, used = limits_for(base, entries, key)
    if group.startswith('ensemble_'):
        tkey, mkey = 'ensemble_fit_seconds', 'fit_memory_gb'
    elif key.startswith('final') and 'final_fit_seconds' in eff:
        tkey, mkey = 'final_fit_seconds', 'final_fit_memory_gb'
    else:
        tkey, mkey = 'fit_seconds', 'fit_memory_gb'
    return eff[tkey] * scale, eff.get(mkey, eff['fit_memory_gb']), used


def killed_r_process(rec):
    """A fit whose R process was killed by the kernel (Slurm's job memory
    limit) before the runner's own memory check fired."""
    return rec.get('reason') == 'error' and 'failed (-9)' in (rec.get('error') or '')


def reopenable(rec, seconds, memory_gb):
    """A fit that failed on a limit lower than the one that now applies."""
    if rec.get('status') != 'failed':
        return False
    old = rec.get('limits') or {}
    reason = 'memory' if killed_r_process(rec) else rec.get('reason')
    if reason == 'timeout':
        return old.get('seconds', 0) < seconds - 1e-9
    if reason == 'memory':
        return old.get('memory_gb', 0) < memory_gb - 1e-9
    return False


def reopenable_steps(state, protocol, group, entries):
    """Failed steps of a job that the current limits would let run again.
    Stage-2 steps are compared at scale 1 and so reopen only when the memory
    limit or the base time limit rose."""
    out = []
    for key, rec in state.get('steps', {}).items():
        if rec.get('status') != 'failed':
            continue
        seconds, mem, _ = step_limits(protocol['limits'], entries, group, key)
        if key.startswith('stage2'):
            seconds = (rec.get('limits') or {}).get('seconds', 0)   # never reopen on time
        if reopenable(rec, seconds, mem):
            out.append(key)
    return out
