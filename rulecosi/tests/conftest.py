"""Shared fixtures for the RuleCOSI / RCProb test suite.

Small, deterministic problems from scikit-learn's bundled datasets, so the
tests need no network and no files from the experiment folders.
"""
import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

from rulecosi import RuleCOSIClassifier


def _data(name):
    if name == 'binary':
        X, y = load_breast_cancer(return_X_y=True)
        rng = np.random.RandomState(0)
        idx = rng.choice(len(y), 300, replace=False)
        return X[idx].astype(float), y[idx]
    X, y = load_wine(return_X_y=True)
    return X.astype(float), y


def make_ensemble(kind, X, y, n_estimators=10, max_depth=3, seed=0):
    if kind == 'RF':
        return RandomForestClassifier(n_estimators=n_estimators,
                                      max_depth=max_depth,
                                      random_state=seed).fit(X, y)
    return GradientBoostingClassifier(n_estimators=n_estimators,
                                      max_depth=max_depth,
                                      random_state=seed).fit(X, y)


CASES = [('binary', 'RF'), ('binary', 'GBM'), ('multiclass', 'RF'),
         ('multiclass', 'GBM')]


@pytest.fixture(params=CASES, ids=[f'{a}-{b}' for a, b in CASES])
def case(request):
    task, ens = request.param
    X, y = _data(task)
    return dict(task=task, ens_kind=ens, X=X, y=y,
                ens=make_ensemble(ens, X, y))


def fit(case, **kw):
    params = dict(conf_threshold=0.5, cov_threshold=0.0, c=0.25)
    params.update(kw)
    return RuleCOSIClassifier(base_ensemble=case['ens'], **params).fit(
        case['X'], case['y'])


def ruleset_key(model):
    """Exact, process-independent description of a fitted ruleset:
    ordered list of (sorted exact conditions, consequent)."""
    out = []
    for r in model.simplified_ruleset_.rules:
        conds = tuple(sorted((int(c[1].att_index), c[1].op.__name__,
                              float(c[1].value)) for c in r.A))
        out.append((conds, int(np.ravel(r.y)[0])))
    return out


def covered_mask(rule, X):
    _, mask = rule.predict(X)
    return np.asarray(mask, dtype=bool)
