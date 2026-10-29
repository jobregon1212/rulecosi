"""RuleCOSI+ reproduction tests.

The current exact mode (estimation_mode='exact', default rule_proba) must
equal the RuleCOSI+ reference built by tests/oracle/build_oracle.py
(0.0.2 + working _simplify_conditions + merge-time simplification) rule for
rule, with predict_proba equal to within the probability floor (1e-12).
Multiclass GBM is excluded: its leaf vectors and consequents were redefined
on purpose.

Set RULECOSI_ORACLE to the oracle directory; the tests are skipped otherwise.
"""
import json
import os
import pickle
import subprocess
import sys

import numpy as np
import pytest

from rulecosi import RuleCOSIClassifier
from rulecosi.tests.conftest import CASES, _data, make_ensemble

ORACLE = os.environ.get('RULECOSI_ORACLE')
pytestmark = pytest.mark.skipif(
    not ORACLE, reason='RULECOSI_ORACLE not set (see tests/oracle/build_oracle.py)')

CONFIGS = [(0.5, 0.0, 0.25), (0.95, 0.0, 0.25), (0.5, 0.01, 0.1)]

_TRACE = r'''
import sys, pickle, json, numpy as np
sys.path.insert(0, sys.argv[1])
from rulecosi import RuleCOSIClassifier
X, y, ens, cfg, kw = pickle.load(open(sys.argv[2], 'rb'))
log = []
def snap(rs):
    return [[sorted([int(c[1].att_index), c[1].op.__name__, float(c[1].value)] for c in r.A),
             int(np.ravel(r.y)[0]), round(float(r.conf), 12), round(float(r.cov), 12)] for r in rs]
def wrap(name):
    f = getattr(RuleCOSIClassifier, name)
    def g(self, *a, **k):
        res = f(self, *a, **k)
        log.append([name, snap(res if name == '_combine_rulesets' else a[0])])
        return res
    setattr(RuleCOSIClassifier, name, g)
for n in ['_combine_rulesets', '_sequential_covering_pruning', '_simplify_rulesets']:
    wrap(n)
m = RuleCOSIClassifier(base_ensemble=ens, conf_threshold=cfg[0], cov_threshold=cfg[1], c=cfg[2], **kw).fit(X, y)
final = [[sorted([int(c[1].att_index), c[1].op.__name__, float(c[1].value)] for c in r.A), int(np.ravel(r.y)[0])]
         for r in m.simplified_ruleset_.rules]
print(json.dumps(dict(log=log, final=final, proba=m.predict_proba(X).tolist())))
'''


def _run(root, case_file):
    r = subprocess.run([sys.executable, '-c', _TRACE, root, case_file],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout)


REPRO_CASES = [c for c in CASES if c != ('multiclass', 'GBM')]


@pytest.mark.parametrize('task,ens_kind', REPRO_CASES)
@pytest.mark.parametrize('cfg', CONFIGS)
def test_exact_mode_reproduces_rcplus(task, ens_kind, cfg, tmp_path):
    import rulecosi
    current_root = os.path.dirname(os.path.dirname(rulecosi.__file__))
    X, y = _data(task)
    ens = make_ensemble(ens_kind, X, y, n_estimators=15)
    f_cur, f_ora = tmp_path / 'cur.pkl', tmp_path / 'ora.pkl'
    pickle.dump((X, y, ens, cfg, dict(estimation_mode='exact')), open(f_cur, 'wb'))
    pickle.dump((X, y, ens, cfg, {}), open(f_ora, 'wb'))
    cur, ora = _run(current_root, str(f_cur)), _run(ORACLE, str(f_ora))
    # every intermediate ruleset (combination, pruning, generalization)
    assert len(cur['log']) == len(ora['log'])
    for i, (a, b) in enumerate(zip(cur['log'], ora['log'])):
        assert a == b, f'first divergence at step {i} ({a[0]})'
    # final ruleset and probabilities
    assert cur['final'] == ora['final']
    np.testing.assert_allclose(np.array(cur['proba']), np.array(ora['proba']),
                               atol=1.1e-12, rtol=0)
