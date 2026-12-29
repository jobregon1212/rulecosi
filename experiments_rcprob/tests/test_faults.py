"""Fault-injection tests: interrupted, killed, timed-out, memory-limited and
duplicated jobs must leave the experiment exactly as an uninterrupted run
would, apart from failures the protocol defines (timeout, memory, crash)."""
import gzip
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
SMALL = ROOT / 'tests' / 'protocol_small.yaml'
PY = sys.executable


def _env():
    env = dict(os.environ)
    env.setdefault('OMP_NUM_THREADS', '1')
    return env


def _cli(*args, check=True):
    return subprocess.run([PY, '-W', 'ignore', '-m', 'rcprob_exp', *map(str, args)],
                          cwd=ROOT, env=_env(), capture_output=True, text=True, check=check)


def _manifest(tmp, protocol=SMALL, groups=('ensemble_full', 'rc_raw'), ens='GBM'):
    _cli('manifest', '--protocol', protocol, '--out', tmp / 'all.jsonl',
         '--groups', *groups, '--datasets', 'wisconsin')
    rows = [json.loads(l) for l in open(tmp / 'all.jsonl')]
    rows = [r for r in rows if r['fold'] == 1 and r['ens'] == ens]
    for i, r in enumerate(rows):
        r['index'] = i
    (tmp / 'm.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return tmp / 'm.jsonl', len(rows)


def _run(manifest, results, index, protocol=SMALL, kill_after=None, sig=signal.SIGTERM):
    p = subprocess.Popen([PY, '-W', 'ignore', '-m', 'rcprob_exp', 'run', '--protocol', protocol,
                          '--manifest', manifest, '--results', results, '--index', str(index)],
                         cwd=ROOT, env=_env(), start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if kill_after is not None:
        time.sleep(kill_after)
        if p.poll() is None:
            if sig == signal.SIGKILL:
                os.killpg(p.pid, signal.SIGKILL)   # node failure: parent and child die
            else:
                p.send_signal(sig)                 # Slurm stop: only the job gets the signal
    p.wait()
    return p.returncode


def _outputs(results):
    """Everything a result depends on: predictions and the metric/selection
    part of every result.json (fit times excluded)."""
    out = {}
    for f in sorted(Path(results).rglob('predictions.csv.gz')):
        out[str(f.relative_to(results))] = gzip.decompress(f.read_bytes())
    for f in sorted(Path(results).rglob('result.json')):
        r = json.loads(f.read_text())
        r.pop('fit_steps', None)
        if 'search_stats' in r:
            for it in r['search_stats']['iterations']:
                for k in [k for k in it if k.startswith('time')]:
                    it.pop(k)
            r['search_stats'].pop('stages')
        out[str(f.relative_to(results))] = json.dumps(r, sort_keys=True)
    return out


@pytest.fixture(scope='module')
def reference(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('ref')
    manifest, n = _manifest(tmp)
    for i in range(n):
        assert _run(manifest, tmp / 'res', i) == 0
    return manifest, n, _outputs(tmp / 'res')


def test_interrupted_and_killed_jobs_resume_to_identical_results(reference, tmp_path):
    manifest, n, ref = reference
    res = tmp_path / 'res'
    rng = random.Random(1)
    stops = kills = 0
    for i in range(n):
        killed_once = False
        while True:
            if not killed_once and rng.random() < 0.3:
                code = _run(manifest, res, i, kill_after=rng.uniform(0.8, 2.5), sig=signal.SIGKILL)
                killed_once, kills = True, kills + 1
            else:
                code = _run(manifest, res, i, kill_after=rng.uniform(0.6, 1.8))
                stops += code == 99
            if code == 0 and json.loads((res / _name(manifest, i) / 'state.json').read_text()).get('done'):
                break
            assert code in (0, 99, -9, -15), code   # -15: stopped before Python started
    assert stops >= 5 and kills >= 1, (stops, kills)
    assert _outputs(res) == ref


def _name(manifest, i):
    from rcprob_exp.runner import job_name
    return job_name([json.loads(l) for l in open(manifest)][i])


def _tight(tmp_path, name, **limits):
    p = yaml.safe_load(open(SMALL))
    p['ensembles']['grid'] = {'n_estimators': [300], 'max_depth': [6]}
    p['limits'].update(limits)
    proto = tmp_path / f'{name}.yaml'
    yaml.safe_dump(p, open(proto, 'w'))
    return proto


@pytest.mark.parametrize('name,limits,reason', [
    ('time', dict(ensemble_fit_seconds=0.05), 'timeout'),
    ('memory', dict(fit_memory_gb=0.02), 'memory')])
def test_time_and_memory_limits_are_recorded_not_retried(tmp_path, name, limits, reason):
    proto = _tight(tmp_path, name, **limits)
    manifest, n = _manifest(tmp_path, protocol=proto, groups=('ensemble_full', 'rc_raw'))
    for i in range(n):
        assert _run(manifest, tmp_path / 'res', i, protocol=proto) == 0
    states = [json.loads((tmp_path / 'res' / _name(manifest, i) / 'state.json').read_text())
              for i in range(n)]
    reasons = {v.get('reason') for s in states for v in s['steps'].values() if v['status'] == 'failed'}
    assert reason in reasons
    assert states[0]['summary']['status'] == 'dnf'          # every grid point failed
    assert states[1]['summary']['status'] == 'dnf'          # so the rule job cannot run
    before = [s['steps'] for s in states]
    for i in range(n):                                      # running again changes nothing
        assert _run(manifest, tmp_path / 'res', i, protocol=proto) == 0
    after = [json.loads((tmp_path / 'res' / _name(manifest, i) / 'state.json').read_text())['steps']
             for i in range(n)]
    assert before == after
    out = _cli('status', '--protocol', proto, '--manifest', manifest, '--results', tmp_path / 'res').stdout
    assert 'failed fits' in out and reason in out


def test_lock_of_a_dead_process_is_taken_over_at_once(tmp_path):
    from rcprob_exp.store import JobStore
    a = JobStore(tmp_path / 'job')
    a.acquire()
    a._stop_heartbeat.set()
    lock = json.loads(a.lock_path.read_text())
    lock['pid'] = 2 ** 22 - 7                                # no such process
    a.lock_path.write_text(json.dumps(lock))
    b = JobStore(tmp_path / 'job')
    b.acquire()
    b.release()
    assert 'dead process' in (tmp_path / 'job' / 'events.log').read_text()


def test_a_step_that_kills_the_job_twice_is_marked_crash(tmp_path):
    from rcprob_exp.store import JobStore
    st = JobStore(tmp_path / 'job', max_crash_attempts=2)
    assert st.begin('s') is None             # first run dies here
    st2 = JobStore(tmp_path / 'job', max_crash_attempts=2)
    assert st2.begin('s') is None            # retried once
    st3 = JobStore(tmp_path / 'job', max_crash_attempts=2)
    rec = st3.begin('s')
    assert rec['status'] == 'failed' and rec['reason'] == 'crash'
    st4 = JobStore(tmp_path / 'job')
    st4.state['steps']['t'] = {'status': 'interrupted', 'attempts': 0}
    assert st4.begin('t') is None and st4.step('t')['attempts'] == 0   # a Slurm stop is not a crash


def test_second_copy_of_a_job_is_refused_and_stale_lock_taken_over(reference, tmp_path):
    from rcprob_exp import store as store_mod
    from rcprob_exp.store import JobStore, LockBusy
    a = JobStore(tmp_path / 'job')
    a.acquire()
    with pytest.raises(LockBusy):
        JobStore(tmp_path / 'job').acquire()
    a._stop_heartbeat.set()
    lock = json.loads(a.lock_path.read_text())
    lock['heartbeat'] -= store_mod.STALE_LOCK_SECONDS + 1
    a.lock_path.write_text(json.dumps(lock))
    b = JobStore(tmp_path / 'job')
    b.acquire()
    b.release()
    assert 'lock_takeover' in (tmp_path / 'job' / 'events.log').read_text()


def test_manual_reset_reruns_only_that_step_and_is_logged(tmp_path):
    proto = _tight(tmp_path, 'time', ensemble_fit_seconds=0.05)
    manifest, n = _manifest(tmp_path, protocol=proto, groups=('ensemble_full',))
    assert _run(manifest, tmp_path / 'res', 0, protocol=proto) == 0
    state_path = tmp_path / 'res' / _name(manifest, 0) / 'state.json'
    steps = json.loads(state_path.read_text())['steps']
    failed = sorted(k for k, v in steps.items() if v['status'] == 'failed')
    assert failed
    _cli('reset-step', '--protocol', proto, '--results', tmp_path / 'res', '--job', _name(manifest, 0),
         '--step', failed[0], '--reason', 'test')
    assert failed[0] not in json.loads(state_path.read_text())['steps']
    assert _run(manifest, tmp_path / 'res', 0, protocol=proto) == 0
    after = json.loads(state_path.read_text())['steps']
    assert after[failed[0]]['status'] == 'failed'            # same limit, same outcome
    assert {k: v for k, v in after.items() if k != failed[0]} == \
        {k: v for k, v in steps.items() if k != failed[0]}
    log = (tmp_path / 'res' / 'AMENDMENTS.log').read_text()
    assert 'reset-step' in log and 'test' in log


def test_ensemble_reset_requires_cascade_and_supersedes_dependents(tmp_path):
    manifest, n = _manifest(tmp_path, groups=('ensemble_full', 'rc_raw'))
    for i in range(n):
        assert _run(manifest, tmp_path / 'res', i) == 0
    ens, rc = _name(manifest, 0), _name(manifest, 1)
    args = ('reset-step', '--protocol', SMALL, '--results', tmp_path / 'res', '--job', ens,
            '--step', 'final', '--reason', 'test', '--force')
    r = _cli(*args, check=False)
    assert r.returncode != 0 and 'cascade' in r.stderr
    assert (tmp_path / 'res' / rc / 'state.json').exists()
    _cli(*args, '--cascade')
    assert not (tmp_path / 'res' / rc).exists()
    moved = list((tmp_path / 'res' / '_superseded').glob(f'*/{rc}/state.json'))
    assert len(moved) == 1
    for i in range(n):                                     # both rerun to the same result
        assert _run(manifest, tmp_path / 'res', i) == 0
    old = json.loads(moved[0].read_text())['summary']
    new = json.loads((tmp_path / 'res' / rc / 'state.json').read_text())['summary']
    assert old == new
    assert 'supersede-job' in (tmp_path / 'res' / 'AMENDMENTS.log').read_text()


def test_override_limits_reopens_only_matching_failures_and_is_logged(tmp_path):
    p = yaml.safe_load(open(SMALL))
    p['ensembles']['grid'] = {'n_estimators': [300], 'max_depth': [5, 6]}
    p['limits']['ensemble_fit_seconds'] = 0.05
    proto = tmp_path / 'two.yaml'
    yaml.safe_dump(p, open(proto, 'w'))
    manifest, n = _manifest(tmp_path, protocol=proto, groups=('ensemble_full',))
    res = tmp_path / 'res'
    assert _run(manifest, res, 0, protocol=proto) == 0
    job = _name(manifest, 0)
    state_path = res / job / 'state.json'
    before = json.loads(state_path.read_text())
    assert before['summary']['status'] == 'dnf'
    _cli('override-limits', '--protocol', proto, '--results', res, '--job', job,
         '--steps', 'grid/00/*', 'final', 'inner/*', '--ensemble-fit-seconds', 600, '--reason', 'test')
    assert _run(manifest, res, 0, protocol=proto) == 0
    after = json.loads(state_path.read_text())
    for k, v in after['steps'].items():
        if not k.startswith('grid/01/'):
            assert v['status'] == 'done' and v['limits']['seconds'] == 600 and v['limits']['overrides']
        else:
            assert v == before['steps'][k]                 # untouched
    assert after['summary']['status'] == 'done'           # one grid point now available
    log = (res / 'AMENDMENTS.log').read_text()
    assert 'override-limits' in log and 'grid/00/*' in log
    out = _cli('status', '--protocol', proto, '--manifest', manifest, '--results', res).stdout
    assert 'overridden=7' in out


def test_only_entries_a_job_reads_change_its_identity():
    from rcprob_exp.versions import identity
    base = yaml.safe_load(open(SMALL))

    def ident(change, group):
        p = json.loads(json.dumps(base))
        change(p)
        return identity(p, group)['design_hash']
    same = lambda p: None
    harmless = {
        'limits': lambda p: p['limits'].update(fit_seconds=1234, fit_memory_gb=64),
        'datasets': lambda p: p['datasets'].append('new_dataset'),
        'repeats': lambda p: p['outer'].update(repeats=p['outer']['repeats'] + 1),
        'dt space': lambda p: p['spaces']['dt']['max_depth'].update(high=20),
        'another group': lambda p: p['groups']['dt'].update(calibrators=['temperature', 'x']),
    }
    for name, ch in harmless.items():
        assert ident(ch, 'rc_raw') == ident(same, 'rc_raw'), name
    relevant = {
        'rc space': lambda p: p['spaces']['rc']['c'].update(high=0.6),
        'n_configs': lambda p: p.update(n_configs=p['n_configs'] + 1),
        'ensemble grid': lambda p: p['ensembles']['grid'].update(max_depth=[2, 3, 4]),
        'arm': lambda p: p['rc_arms']['exact'].update(pessimistic='approx'),
        'base_seed': lambda p: p.update(base_seed=1),
        'folds': lambda p: p['outer'].update(folds=10),
    }
    for name, ch in relevant.items():
        assert ident(ch, 'rc_raw') != ident(same, 'rc_raw'), name
    assert ident(relevant['rc space'], 'dt') == ident(same, 'dt')
    assert ident(harmless['dt space'], 'dt') != ident(same, 'dt')


def test_changes_stop_only_unfinished_jobs_that_depend_on_them(tmp_path):
    manifest, n = _manifest(tmp_path, groups=('ensemble_full', 'rc_raw'))
    res = tmp_path / 'res'
    for i in range(n):
        assert _run(manifest, res, i) == 0
    rc_state = res / _name(manifest, 1) / 'state.json'
    st = json.loads(rc_state.read_text())
    assert st['steps']['final/exact']['code']['rulecosi']          # code recorded per fit

    # a job left unfinished, then the rc space changes: the rc job stops, the ensemble job does not
    st['steps'].pop('final/exact'); st['done'] = False; st.pop('summary')
    rc_state.write_text(json.dumps(st))
    p = yaml.safe_load(open(SMALL))
    p['spaces']['rc']['c']['high'] = 0.6
    p['limits']['fit_seconds'] = 900
    p['limits']['final_fit_seconds'] = 1800
    changed = tmp_path / 'changed.yaml'
    yaml.safe_dump(p, open(changed, 'w'))
    assert _run(manifest, res, 1, protocol=changed) == 4
    assert _run(manifest, res, 0, protocol=changed) == 0            # finished: never stopped
    out = _cli('status', '--protocol', changed, '--manifest', manifest, '--results', res).stdout
    assert 'blocked: 1' in out and 'protocol entry spaces' in out

    # only limits changed: the unfinished job continues
    p['spaces']['rc']['c']['high'] = yaml.safe_load(open(SMALL))['spaces']['rc']['c']['high']
    yaml.safe_dump(p, open(changed, 'w'))
    assert _run(manifest, res, 1, protocol=changed) == 0
    assert json.loads(rc_state.read_text())['steps']['final/exact']['limits']['seconds'] == 1800

    # a method version raised after the job finished: listed, not stopped
    st = json.loads(rc_state.read_text())
    st['identity']['versions']['rc'] = 0
    rc_state.write_text(json.dumps(st))
    assert _run(manifest, res, 1) == 0
    out = _cli('status', '--protocol', SMALL, '--manifest', manifest, '--results', res).stdout
    assert 'done_earlier: 1' in out and 'rc version 0 -> 1' in out
    # and the same job unfinished: stopped
    st['done'] = False
    rc_state.write_text(json.dumps(st))
    assert _run(manifest, res, 1) == 4


def _spawn_r(code):
    import subprocess
    subprocess.run(['Rscript', '-e', code], check=True)


@pytest.mark.skipif(__import__('shutil').which('Rscript') is None, reason='R not installed')
@pytest.mark.parametrize('code,limits,status', [
    ('Sys.sleep(60)', (1.0, 4000), 'timeout'),
    ('x <- numeric(1e8); Sys.sleep(60)', (30.0, 300), 'memory')])
def test_limits_cover_r_subprocesses_and_leave_no_orphans(code, limits, status):
    """inTrees and SIRUS run in an R process started by the fit: its memory
    counts toward the limit and it is killed with the fit."""
    import subprocess
    from rcprob_exp.isolation import run_isolated
    out = run_isolated(_spawn_r, (code,), *limits)
    assert out.status == status
    time.sleep(0.5)
    ps = subprocess.run(['pgrep', '-f', code], capture_output=True, text=True).stdout.split()
    assert ps == []


def test_raising_the_final_limit_reopens_only_failed_final_fits(tmp_path):
    """Pilot amendment: final fits that failed on the old final-fit limit run
    again when the limit is raised; search fits and finished fits are kept."""
    p = yaml.safe_load(open(SMALL))
    p['limits']['final_fit_seconds'] = 0.001
    tight = tmp_path / 'tight.yaml'
    yaml.safe_dump(p, open(tight, 'w'))
    manifest, n = _manifest(tmp_path, protocol=tight, groups=('ensemble_full', 'ensemble_two_thirds', 'dt'))
    res = tmp_path / 'res'
    for i in range(n):
        assert _run(manifest, res, i, protocol=tight) == 0
    dt_state = res / _name(manifest, 2) / 'state.json'
    before = json.loads(dt_state.read_text())
    assert before['steps']['final/full']['reason'] == 'timeout'
    assert before['summary']['parts']['full']['status'] == 'dnf'
    p['limits']['final_fit_seconds'] = 3600
    loose = tmp_path / 'loose.yaml'
    yaml.safe_dump(p, open(loose, 'w'))
    out = _cli('status', '--protocol', loose, '--manifest', manifest, '--results', res).stdout
    assert 'partial=1' in out                                   # the dt job is to be resubmitted
    assert _run(manifest, res, 2, protocol=loose) == 0
    after = json.loads(dt_state.read_text())
    assert after['steps']['final/full']['status'] == 'done'
    assert after['steps']['final/full']['limits']['seconds'] == 3600
    assert after['summary']['parts']['full']['status'] == 'done'
    for k, v in before['steps'].items():
        if k.startswith('hpo/'):
            assert after['steps'][k] == v                        # search fits untouched
    assert 'step_reopened' in (res / _name(manifest, 2) / 'events.log').read_text()
    assert _run(manifest, res, 2, protocol=loose) == 0           # nothing more to do
    assert json.loads(dt_state.read_text())['steps'] == after['steps']


def test_r_process_killed_by_the_kernel_is_a_memory_failure(tmp_path):
    from rcprob_exp.limits import killed_r_process, reopenable
    rec = {'status': 'failed', 'reason': 'error', 'limits': {'seconds': 600, 'memory_gb': 16},
           'error': 'RuntimeError: intrees_bridge.R failed (-9): '}
    assert killed_r_process(rec)
    assert not reopenable(rec, 600, 16) and reopenable(rec, 600, 32)
