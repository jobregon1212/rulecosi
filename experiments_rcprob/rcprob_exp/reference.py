"""Reference check: does a code change alter any results?

    python -m rcprob_exp reference --check   # after any code change, before submitting
    python -m rcprob_exp reference --save    # after raising a method version (or the first time)

Runs a small fixed experiment (reference/protocol_reference.yaml: wisconsin
and glass, repeat 1 fold 1, both ensembles, every group) and compares every
output (predictions, results, rulesets, fit statuses), with times, memory,
limits and code traces removed, against reference/REFERENCE.json.

Identical outputs: the change does not alter results; nothing to do.
Different outputs: the groups that differ are listed with the methods they
depend on. Raise the version of the method whose code changed
(versions.METHOD_VERSIONS, with a line in VERSION_HISTORY), then --save.
Unfinished jobs of that method will stop and ask to be superseded."""
import gzip
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

from .manifest import build_rows
from .protocol import code_trace, load_protocol
from .runner import Job, job_name
from .versions import GROUP_METHODS, METHOD_VERSIONS

ROOT = Path(__file__).resolve().parent.parent
PROTOCOL = ROOT / 'reference' / 'protocol_reference.yaml'
# the cluster keeps its own reference (floating-point results can differ between machines)
DIGEST = Path(os.environ.get('RCPROB_REFERENCE', ROOT / 'reference' / 'REFERENCE.json'))
VOLATILE = {'wall', 'cpu', 'peak_rss_mb', 'limits', 'attempts', 'started', 'code',
            'time', 'heartbeat', 'error', 'identity'}


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()
                if k not in VOLATILE and not k.startswith('time_') and k != 'stages'}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


def _sha(data):
    return hashlib.sha256(data).hexdigest()[:16]


def digest(results):
    out = {}
    for state in sorted(Path(results).rglob('state.json')):
        job = state.parent
        name = str(job.relative_to(results))
        st = json.loads(state.read_text())
        files = {'state': _sha(json.dumps(_clean(
            {'steps': {k: {'status': v['status'], 'reason': v.get('reason')}
                       for k, v in st['steps'].items()},
             'summary': st.get('summary')}), sort_keys=True).encode())}
        for f in sorted((job / 'outputs').rglob('*')):
            if f.is_dir():
                continue
            rel = str(f.relative_to(job))
            if f.suffix == '.json':
                files[rel] = _sha(json.dumps(_clean(json.loads(f.read_text())), sort_keys=True).encode())
            elif f.name.endswith('.gz'):
                files[rel] = _sha(gzip.decompress(f.read_bytes()))
            else:
                files[rel] = _sha(f.read_bytes())
        out[name] = files
    return out


def run_reference(results):
    protocol, _ = load_protocol(PROTOCOL)
    rows = [r for r in build_rows(protocol, None, None) if r['rep'] == 1 and r['fold'] == 1]
    codes = {}
    for row in rows:
        codes[job_name(row)] = Job(protocol, None, row, results).run()
    bad = {k: v for k, v in codes.items() if v != 0}
    if bad:
        sys.exit(f'reference run did not finish: {bad}')
    return digest(results)


def main(save):
    with tempfile.TemporaryDirectory() as tmp:
        current = run_reference(tmp)
    if save:
        DIGEST.write_text(json.dumps({'versions': METHOD_VERSIONS, 'code': code_trace(),
                                      'jobs': current}, indent=1, sort_keys=True) + '\n')
        print(f'reference saved: {len(current)} jobs')
        return 0
    if not DIGEST.exists():
        sys.exit('no reference saved yet; run with --save')
    ref = json.loads(DIGEST.read_text())
    differ = sorted(j for j in set(ref['jobs']) | set(current) if ref['jobs'].get(j) != current.get(j))
    raised = {m for m, v in METHOD_VERSIONS.items() if ref['versions'].get(m) != v}
    if not differ:
        print(f'identical outputs on {len(current)} reference jobs: the code change does not alter results')
        if raised:
            print(f'note: versions raised for {sorted(raised)} although outputs are identical')
        return 0
    groups = sorted({j.split('/')[0] for j in differ})
    unexplained = [g for g in groups if not raised & set(GROUP_METHODS[g])]
    print(f'outputs differ in {len(differ)} of {len(current)} reference jobs, groups: {groups}')
    for j in differ[:10]:
        a, b = ref['jobs'].get(j, {}), current.get(j, {})
        print(f'  {j}: ' + ', '.join(sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))))
    if unexplained:
        print('no version raised for: ' + '; '.join(
            f'{g} (depends on {", ".join(GROUP_METHODS[g])})' for g in unexplained))
        print('raise the version of the method whose code changed, then run --save')
        return 1
    print(f'explained by raised versions {sorted(raised)}; run --save to store the new reference')
    return 0
