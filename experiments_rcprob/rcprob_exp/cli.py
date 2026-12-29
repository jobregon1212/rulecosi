"""Command line: build the manifest, run jobs, inspect and repair state.

    python -m rcprob_exp manifest  --out manifest.jsonl [--groups ...] [--datasets ...]
    python -m rcprob_exp run       --manifest M --index I --results R
    python -m rcprob_exp run-local --manifest M --results R [--groups ...]
    python -m rcprob_exp status    --manifest M --results R
    python -m rcprob_exp resubmit  --manifest M --results R
    python -m rcprob_exp reset-step  --results R --job NAME --step KEY --reason TEXT
    python -m rcprob_exp release-lock --results R --job NAME --reason TEXT
    python -m rcprob_exp supersede-job --results R --job NAME --reason TEXT [--cascade]
    python -m rcprob_exp reference --check | --save
    python -m rcprob_exp check-data
    python -m rcprob_exp plan      --manifest M --results R --active FILE --budget N
    python -m rcprob_exp override-limits --results R --job NAME [--steps GLOB ...]
                         [--fit-seconds S] [--ensemble-fit-seconds S] [--memory-gb G]
                         --reason TEXT [--cascade]

Manual repairs never touch finished steps unless --force is given, and every
repair is written to the job's events.log and to results/AMENDMENTS.log."""
import argparse
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

from .manifest import build_rows, read_manifest, write_manifest
from .protocol import load_protocol
from .runner import EXIT_REFUSED, EXIT_BUSY, EXIT_DONE, EXIT_INTERRUPTED, EXIT_WAITING, Job, job_name
from .limits import FIELDS, overrides_path, read_overrides, reopenable_steps, step_matches
from .store import Blocked, JobStore
from .versions import differences, identity


def _job_state(results, row, protocol=None):
    """Status of one job. 'done_earlier' and 'dnf_earlier': finished before a
    change in what its results depend on; 'blocked': unfinished and started
    before such a change (it will refuse to run until superseded)."""
    path = Path(results) / job_name(row) / 'state.json'
    if not path.exists():
        return 'not_started', {}
    state = json.loads(path.read_text())
    changed = differences(state.get('identity') or {}, identity(protocol, row['group'])) if protocol else []
    steps = Counter(v['status'] for v in state['steps'].values())
    reasons = Counter(v.get('reason') for v in state['steps'].values() if v['status'] == 'failed')
    reasons['overridden'] = sum(1 for v in state['steps'].values() if v.get('limits', {}).get('overrides'))
    if state.get('done') and protocol and reopenable_steps(
            state, protocol, row['group'], read_overrides(results, job_name(row))):
        return 'partial', {**steps, **reasons, 'changed': changed, 'reopen': True}
    if state.get('done'):
        st = 'done' if state['summary'].get('status') == 'done' else 'dnf'
        return (st + '_earlier' if changed else st), {**steps, **reasons, 'changed': changed}
    lock = Path(results) / job_name(row) / 'lock.json'
    if lock.exists() and time.time() - json.loads(lock.read_text()).get('heartbeat', 0) < 600:
        return 'running', dict(steps)
    return ('blocked' if changed else 'partial'), {**steps, **reasons, 'changed': changed}


def _ranges(idx):
    idx, out, i = sorted(idx), [], 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and idx[j + 1] == idx[j] + 1:
            j += 1
        out.append(str(idx[i]) if i == j else f'{idx[i]}-{idx[j]}')
        i = j + 1
    return ','.join(out)


def _amend(results, text):
    with open(Path(results) / 'AMENDMENTS.log', 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")}  {text}\n')


def _dependents(protocol, results, job):
    """Result folders of jobs that read the given ensemble job."""
    group, rest = job.split('/', 1)
    out = []
    for g, spec in protocol['groups'].items():
        needs = spec.get('needs') or []
        needs = [needs] if isinstance(needs, str) else needs
        if group in needs and (Path(results) / g / rest / 'state.json').exists():
            out.append(f'{g}/{rest}')
    return out


def _supersede(results, job, reason, stamp):
    src = Path(results) / job
    dst = Path(results) / '_superseded' / stamp / job
    dst.parent.mkdir(parents=True, exist_ok=True)
    if (src / 'lock.json').exists():
        held = json.loads((src / 'lock.json').read_text())
        if time.time() - held.get('heartbeat', 0) < 600:
            sys.exit(f'{job} is running ({held}); stop it first')
    shutil.move(str(src), str(dst))
    _amend(results, f'supersede-job {job} -> _superseded/{stamp}: {reason}')


def _needs_done(protocol, results, row):
    """True when every ensemble job the row reads has finished (done or dnf)."""
    spec = protocol['groups'][row['group']]
    needs = spec.get('needs') or []
    needs = [needs] if isinstance(needs, str) else needs
    kinds = protocol['ensembles']['kinds'] if row['ens'] == 'own' else [row['ens']]
    for g in needs:
        for k in kinds:
            path = Path(results) / job_name({**row, 'group': g, 'ens': k}) / 'state.json'
            if not path.exists() or not json.loads(path.read_text()).get('done'):
                return False
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(prog='rcprob_exp')
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('manifest', 'run', 'run-local', 'status', 'resubmit', 'reset-step', 'release-lock',
                 'supersede-job', 'override-limits', 'reference', 'check-data', 'plan'):
        sp = sub.add_parser(name)
        sp.add_argument('--protocol', default=None)
        if name == 'manifest':
            sp.add_argument('--out', required=True)
            sp.add_argument('--first-fold', action='store_true',
                            help='only repeat 1, fold 1 (pilot); the jobs are the same as in the full run')
            sp.add_argument('--groups', nargs='*')
            sp.add_argument('--datasets', nargs='*')
        if name in ('run', 'run-local', 'status', 'resubmit', 'plan'):
            sp.add_argument('--manifest', required=True)
        if name == 'plan':
            sp.add_argument('--active', required=True, help='file with the manifest indices queued or running')
            sp.add_argument('--budget', type=int, required=True)
            sp.add_argument('--big', default='', help='datasets whose jobs get --mem-big')
            sp.add_argument('--mem', default='20G')
            sp.add_argument('--mem-big', default='40G')
        if name == 'reference':
            g = sp.add_mutually_exclusive_group(required=True)
            g.add_argument('--check', action='store_true')
            g.add_argument('--save', action='store_true')
        if name not in ('manifest', 'reference', 'check-data'):
            sp.add_argument('--results', required=True)
        if name == 'run':
            sp.add_argument('--index', type=int, required=True)
        if name in ('run-local', 'resubmit', 'status'):
            sp.add_argument('--groups', nargs='*')
        if name in ('reset-step', 'release-lock', 'supersede-job', 'override-limits'):
            sp.add_argument('--job', required=True)
            sp.add_argument('--reason', required=True)
        if name == 'reset-step':
            sp.add_argument('--step', required=True)
            sp.add_argument('--force', action='store_true')
        if name == 'override-limits':
            sp.add_argument('--steps', nargs='*', help='glob patterns, e.g. "hpo/exact/*"; default all')
            sp.add_argument('--fit-seconds', type=float)
            sp.add_argument('--ensemble-fit-seconds', type=float)
            sp.add_argument('--memory-gb', type=float)
        if name in ('reset-step', 'supersede-job', 'override-limits'):
            sp.add_argument('--cascade', action='store_true',
                            help='also supersede the jobs that used this ensemble')
    a = ap.parse_args(argv)
    if a.cmd == 'reference':
        from .reference import main as reference_main
        return reference_main(a.save)
    protocol, phash = load_protocol(a.protocol)

    if a.cmd == 'check-data':
        from .data import data_dir, load_dataset
        missing = [d for d in protocol['datasets'] if not (data_dir() / f'{d}.csv').exists()]
        if missing:
            sys.exit(f'missing in {data_dir()}: {missing}')
        for d in protocol['datasets']:
            X, y, _ = load_dataset(d)
            print(f'{d:14s} {X.shape[0]:7d} x {X.shape[1]:3d}  classes {len(set(y))}')
        return 0

    if a.cmd == 'manifest':
        rows = build_rows(protocol, a.groups, a.datasets)
        if a.first_fold:
            rows = [r for r in rows if r['rep'] == 1 and r['fold'] == 1]
            for i, r in enumerate(rows):
                r['index'] = i
        write_manifest(a.out, rows)
        print(f'{len(rows)} jobs, protocol {phash[:12]}')
        return 0

    if a.cmd == 'run':
        row = read_manifest(a.manifest)[a.index]
        try:
            job = Job(protocol, phash, row, a.results)
        except Blocked as e:
            print(e, file=sys.stderr)
            return EXIT_REFUSED
        return job.run()

    if a.cmd == 'run-local':
        codes = Counter()
        for row in read_manifest(a.manifest):
            if a.groups and row['group'] not in a.groups:
                continue
            try:
                code = Job(protocol, phash, row, a.results).run()
            except Blocked as e:
                print(e, file=sys.stderr)
                code = EXIT_REFUSED
            codes[code] += 1
            if code == EXIT_INTERRUPTED:
                break
        print(dict(codes))
        return 0

    if a.cmd == 'plan':
        # rows to submit now: unfinished, not queued, inputs ready; manifest order
        # (ensembles first), at most budget; printed as "group ranges" lines
        active = set()
        if Path(a.active).exists():
            active = {int(x) for x in Path(a.active).read_text().split() if x.strip()}
        chosen = {}
        n = 0
        # longest jobs first: ensembles before rule jobs (they are needed first),
        # then larger datasets before smaller ones (data file size as the proxy),
        # so the long MiniBooNE jobs do not start last and stretch the run
        from .data import data_dir
        size = {}
        def order(row):
            if row['dataset'] not in size:
                f = data_dir() / f"{row['dataset']}.csv"
                size[row['dataset']] = f.stat().st_size if f.exists() else 0
            return (not row['group'].startswith('ensemble_'), -size[row['dataset']], row['index'])
        for row in sorted(read_manifest(a.manifest), key=order):
            if n >= a.budget:
                break
            if row['index'] in active:
                continue
            st, _ = _job_state(a.results, row, protocol)
            if st not in ('not_started', 'partial') or not _needs_done(protocol, a.results, row):
                continue
            big = row['dataset'] in a.big.split() and not row['group'].startswith('ensemble_')
            mem = a.mem_big if big else a.mem
            chosen.setdefault((row['group'], mem), []).append(row['index'])
            n += 1
        for (g, mem), idx in chosen.items():
            print(g, mem, _ranges(idx))
        return 0

    if a.cmd in ('status', 'resubmit'):
        rows = read_manifest(a.manifest)
        by_group, todo, failed, flagged, settled = {}, [], Counter(), {}, 0
        for row in rows:
            if a.groups and row['group'] not in a.groups:
                continue
            st, counts = _job_state(a.results, row, protocol)
            settled += counts.get('done', 0) + counts.get('failed', 0)
            if st in ('blocked', 'done_earlier', 'dnf_earlier'):
                flagged.setdefault(st, []).append((job_name(row), counts.get('changed')))
            by_group.setdefault(row['group'], Counter())[st] += 1
            for r in ('timeout', 'memory', 'error', 'crash', 'killed', 'overridden'):
                failed[(row['group'], r)] += counts.get(r, 0)
            if st in ('not_started', 'partial'):
                todo.append(row['index'])
        if a.cmd == 'status':
            for g, c in by_group.items():
                print(f'{g:22s} ' + '  '.join(f'{k}={v}' for k, v in sorted(c.items())))
            fails = {k: v for k, v in failed.items() if v}
            if fails:
                print('failed fits (and fits run under overridden limits):', ', '.join(f'{g}:{r}={v}' for (g, r), v in sorted(fails.items())))
            for st, jobs in flagged.items():
                print(f'{st}: {len(jobs)} jobs, e.g. {jobs[0][0]} ({"; ".join(jobs[0][1])})')
            print(f'settled fits: {settled}')
            print(f'jobs to (re)submit: {len(todo)}')
        else:
            if 'blocked' in flagged:
                print(f'{len(flagged["blocked"])} blocked jobs not listed; see status', file=sys.stderr)
            print(_ranges(todo))
        return 0

    deps = _dependents(protocol, a.results, a.job)
    if deps and a.cmd in ('reset-step', 'supersede-job') and not a.cascade:
        sys.exit(f'{a.job} is used by {deps}; rerunning it would leave them on the old ensemble. '
                 'Use --cascade to supersede them too.')
    if a.cmd == 'supersede-job':
        stamp = time.strftime('%Y%m%d-%H%M%S')
        for job in [a.job] + deps:
            _supersede(a.results, job, a.reason, stamp)
        print('superseded:', ', '.join([a.job] + deps))
        return 0

    store = JobStore(Path(a.results) / a.job)
    if a.cmd == 'override-limits':
        values = {'fit_seconds': a.fit_seconds, 'ensemble_fit_seconds': a.ensemble_fit_seconds,
                  'fit_memory_gb': a.memory_gb}
        values = {k: v for k, v in values.items() if v is not None}
        if not values:
            sys.exit('give at least one of --fit-seconds, --ensemble-fit-seconds, --memory-gb')
        entry = {'time': time.strftime('%Y-%m-%dT%H:%M:%S'), 'job': a.job,
                 'steps': a.steps or None, **values, 'reason': a.reason}
        # failed fits that the new limits could change are reopened
        reopen = sorted(k for k, v in store.state['steps'].items()
                        if v['status'] == 'failed' and v.get('reason') in ('timeout', 'memory', 'crash')
                        and step_matches(entry, k))
        if reopen and deps and not a.cascade:
            sys.exit(f'{a.job} is used by {deps}; reopening its failed fits can change the ensemble. '
                     'Use --cascade to supersede them too.')
        with open(overrides_path(a.results), 'a') as f:
            f.write(json.dumps(entry) + '\n')
        if reopen:
            stamp = time.strftime('%Y%m%d-%H%M%S')
            for job in deps:
                _supersede(a.results, job, f'cascade of override-limits {a.job}: {a.reason}', stamp)
            for k in reopen:
                store.log('manual_reset_step', step=k, previous=store.state['steps'].pop(k),
                          reason=f'override-limits: {a.reason}')
            store.state['done'] = False
            store.state.pop('summary', None)
            store.save()
        store.log('limits_override_added', **entry, reopened=reopen)
        _amend(a.results, f'override-limits {a.job} steps={a.steps or "all"} {values} '
                          f'reopened={reopen}: {a.reason}')
        print(f'override recorded; reopened {len(reopen)} failed fits: {reopen}')
        return 0
    if a.cmd == 'release-lock':
        store.log('manual_release_lock', reason=a.reason)
        if store.lock_path.exists():
            store.lock_path.unlink()
        _amend(a.results, f'release-lock {a.job}: {a.reason}')
        return 0
    if a.cmd == 'reset-step':
        rec = store.step(a.step)
        if rec is None:
            sys.exit(f'no step {a.step}')
        if rec['status'] == 'done' and not a.force:
            sys.exit('step is done; use --force to redo a finished step')
        if deps:
            stamp = time.strftime('%Y%m%d-%H%M%S')
            for job in deps:
                _supersede(a.results, job, f'cascade of reset-step {a.job} {a.step}: {a.reason}', stamp)
        store.state['steps'].pop(a.step)
        store.state['done'] = False
        store.state.pop('summary', None)
        store.save()
        store.log('manual_reset_step', step=a.step, previous=rec, reason=a.reason)
        _amend(a.results, f'reset-step {a.job} {a.step} (was {rec.get("status")}/{rec.get("reason")}): {a.reason}')
        return 0


if __name__ == '__main__':
    sys.exit(main())
