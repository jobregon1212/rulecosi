"""Job folder with atomic writes, per-step state, a heartbeat lock and an
event log. A step is the unit that is never repeated once done: one search
configuration, one final fit, one ensemble fit."""
import json
import os
import pickle
import socket
import threading
import time
from pathlib import Path

from .versions import differences

STALE_LOCK_SECONDS = 600
HEARTBEAT_SECONDS = 60


def atomic_write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with open(tmp, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path, obj):
    atomic_write_bytes(path, json.dumps(obj, indent=1, sort_keys=True,
                                        default=_json_default).encode())


def atomic_write_pickle(path, obj):
    atomic_write_bytes(path, pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))


def _json_default(o):
    import numpy as np
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o).__name__)


def _pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class Blocked(RuntimeError):
    pass


class LockBusy(RuntimeError):
    """Another live process holds the job."""


class JobStore:
    """State of one job. Step statuses: running, done, failed, interrupted.
    'failed' carries a reason: timeout, memory, error, crash."""

    def __init__(self, job_dir, identity=None, max_crash_attempts=2):
        """identity: what the job's results depend on (versions.identity).
        Given by the runner; repair commands and readers pass None."""
        self.dir = Path(job_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.identity = identity
        self.max_crash_attempts = max_crash_attempts
        self.state_path = self.dir / 'state.json'
        self.lock_path = self.dir / 'lock.json'
        self._stop_heartbeat = threading.Event()
        self._hb_thread = None
        self.state = self._load_state()

    def _load_state(self):
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text())
            if self.identity and not state.get('done'):
                changed = differences(state.get('identity', {}), self.identity)
                if changed:
                    raise Blocked(
                        f'{self.dir}: unfinished job started before a change that can alter its '
                        f'results ({"; ".join(changed)}). Supersede it to restart under the new '
                        'settings, or undo the change.')
            return state
        return {'identity': self.identity, 'steps': {}, 'done': False}

    def save(self):
        atomic_write_json(self.state_path, self.state)

    def log(self, event, **fields):
        fields.update(event=event, time=time.time(), host=socket.gethostname(),
                      slurm_job=os.environ.get('SLURM_JOB_ID'))
        with open(self.dir / 'events.log', 'a') as f:
            f.write(json.dumps(fields, default=str) + '\n')
            f.flush()
            os.fsync(f.fileno())

    # ---- lock ----
    def acquire(self):
        owner = {'host': socket.gethostname(), 'pid': os.getpid(),
                 'slurm_job': os.environ.get('SLURM_JOB_ID'), 'heartbeat': time.time()}
        if self.lock_path.exists():
            held = json.loads(self.lock_path.read_text())
            age = time.time() - held.get('heartbeat', 0)
            same_slurm_job = held.get('slurm_job') and held.get('slurm_job') == owner['slurm_job']
            dead_local = held.get('host') == owner['host'] and not _pid_alive(held.get('pid'))
            if age < STALE_LOCK_SECONDS and not (same_slurm_job or dead_local):
                raise LockBusy(f'{self.dir} held by {held} ({age:.0f}s ago)')
            self.log('lock_takeover', previous=held, age=age,
                     why='same slurm job' if same_slurm_job else 'dead process' if dead_local else 'stale')
        atomic_write_json(self.lock_path, owner)
        self._hb_thread = threading.Thread(target=self._heartbeat, args=(owner,), daemon=True)
        self._hb_thread.start()
        self.log('job_start')

    def _heartbeat(self, owner):
        while not self._stop_heartbeat.wait(HEARTBEAT_SECONDS):
            owner['heartbeat'] = time.time()
            try:
                atomic_write_json(self.lock_path, owner)
            except OSError:
                pass

    def release(self):
        self._stop_heartbeat.set()
        if self.lock_path.exists():
            self.lock_path.unlink()

    # ---- steps ----
    def step(self, key):
        return self.state['steps'].get(key)

    def result_path(self, key):
        return self.dir / 'steps' / (key.replace('/', '__') + '.pkl')

    def load_result(self, key):
        with open(self.result_path(key), 'rb') as f:
            return pickle.load(f)

    def begin(self, key):
        """Mark a step as running. Returns None if it may run, or the final
        record if the step is already settled (done or failed)."""
        rec = self.state['steps'].get(key)
        if rec and rec['status'] in ('done', 'failed'):
            return rec
        attempts = rec['attempts'] if rec else 0
        if rec and rec['status'] == 'running':
            attempts += 1          # the previous run died without warning
            self.log('crash_detected', step=key, attempts=attempts)
            if attempts >= self.max_crash_attempts:
                rec = {'status': 'failed', 'reason': 'crash', 'attempts': attempts}
                self.state['steps'][key] = rec
                self.save()
                return rec
        self.state['steps'][key] = {'status': 'running', 'attempts': attempts,
                                    'started': time.time()}
        self.save()
        return None

    def finish(self, key, result, info):
        atomic_write_pickle(self.result_path(key), result)
        self.state['steps'][key] = {'status': 'done', **info}
        self.save()

    def fail(self, key, reason, info):
        self.state['steps'][key] = {'status': 'failed', 'reason': reason, **info}
        self.save()
        self.log('step_failed', step=key, reason=reason)

    def interrupt(self, key):
        rec = self.state['steps'].get(key)
        if rec and rec['status'] == 'running':
            rec['status'] = 'interrupted'
            self.save()
            self.log('step_interrupted', step=key)

    def mark_done(self, summary):
        self.state['done'] = True
        self.state['summary'] = summary
        self.save()
        self.log('job_done')
