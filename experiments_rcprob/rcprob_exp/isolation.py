"""Run one fit in a child process under a wall-time and memory limit.

The parent polls the resident memory of the child and of every process it
starts (R for inTrees and SIRUS): the child leads its own process group and
the memory of the whole group is summed. At the memory or time limit the
whole group is killed and the fit is reported as failed. The child never
writes into the job folder, so killing it cannot corrupt results."""
import os
import pickle
import signal
import tempfile
import time
import traceback
import multiprocessing as mp
from dataclasses import dataclass, field

POLL_SECONDS = 0.2
_ctx = mp.get_context('fork')
_current_child = None


@dataclass
class FitOutcome:
    status: str                    # ok, timeout, memory, error, killed
    value: object = None
    wall: float = 0.0
    cpu: float = 0.0
    peak_rss_mb: float = 0.0
    error: str = ''
    info: dict = field(default_factory=dict)


def _rss_mb(pid):
    try:
        with open(f'/proc/{pid}/status') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


def _group_rss_mb(pgid):
    """Resident memory of every process in the process group."""
    total = 0.0
    for d in os.listdir('/proc'):
        if not d.isdigit():
            continue
        try:
            with open(f'/proc/{d}/stat') as f:
                fields = f.read().rsplit(')', 1)[1].split()
            if int(fields[2]) == pgid:          # field 5 of stat: process group
                total += _rss_mb(int(d))
        except (OSError, ValueError, IndexError):
            continue
    return total


def _kill_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    proc.kill()
    proc.join()


def _child(fn, args, out_path):
    import resource
    os.setpgid(0, 0)                   # own process group: R subprocesses join it
    try:
        t, c = time.perf_counter(), time.process_time()
        value = fn(*args)
        ch = resource.getrusage(resource.RUSAGE_CHILDREN)
        peak = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, ch.ru_maxrss) / 1024
        payload = ('ok', value, time.perf_counter() - t,
                   time.process_time() - c + ch.ru_utime + ch.ru_stime, peak, '')
    except MemoryError:
        payload = ('memory', None, 0.0, 0.0, 0.0, traceback.format_exc())
    except Exception:
        payload = ('error', None, 0.0, 0.0, 0.0, traceback.format_exc())
    with open(out_path, 'wb') as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)


def kill_current_child():
    """Used by the signal handler of the job: stop the running fit."""
    if _current_child is not None and _current_child.is_alive():
        _kill_group(_current_child)


def run_isolated(fn, args, time_limit, memory_limit_mb):
    global _current_child
    fd, out_path = tempfile.mkstemp(prefix='fit_', suffix='.pkl')
    os.close(fd)
    proc = _ctx.Process(target=_child, args=(fn, args, out_path))
    t0 = time.perf_counter()
    proc.start()
    _current_child = proc
    peak, status = 0.0, None
    try:
        while proc.is_alive():
            proc.join(POLL_SECONDS)
            rss = _group_rss_mb(proc.pid)
            peak = max(peak, rss)
            if rss > memory_limit_mb:
                status = 'memory'
            elif time.perf_counter() - t0 > time_limit:
                status = 'timeout'
            if status:
                _kill_group(proc)
                break
        wall = time.perf_counter() - t0
        if status:
            return FitOutcome(status, wall=wall, peak_rss_mb=peak)
        if proc.exitcode != 0 or os.path.getsize(out_path) == 0:
            code = proc.exitcode
            reason = 'memory' if code == -signal.SIGKILL else 'killed'
            return FitOutcome(reason, wall=wall, peak_rss_mb=peak,
                              error=f'child exit code {code}')
        with open(out_path, 'rb') as f:
            st, value, fwall, fcpu, child_peak, err = pickle.load(f)
        return FitOutcome(st, value=value, wall=fwall or wall, cpu=fcpu,
                          peak_rss_mb=max(peak, child_peak), error=err)
    finally:
        if proc.is_alive():
            _kill_group(proc)
        else:
            try:                       # an R process left behind by a crashed child
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        _current_child = None
        if os.path.exists(out_path):
            os.remove(out_path)
