"""Tests of the optional ensembles (XGBoost, LightGBM and CatBoost).

Each test is skipped when its package is not installed.

The main check is exact: the raw score that a booster gives to a record is
the sum of the leaf values of its trees, so adding the leaf value of the rule
that covers the record in every tree must reproduce the score reported by the
booster itself, for binary and for multiclass problems.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_wine

from rulecosi import RuleCOSIClassifier


def _data(task):
    if task == 'binary':
        X, y = load_breast_cancer(return_X_y=True)
        idx = np.random.RandomState(0).choice(len(y), 300, replace=False)
        return X[idx].astype(float), y[idx]
    X, y = load_wine(return_X_y=True)
    return X.astype(float), y


def _xgboost():
    xgboost = pytest.importorskip('xgboost')
    return (xgboost.XGBClassifier(random_state=0),
            lambda m, X: m.predict(X, output_margin=True))


def _lightgbm():
    lightgbm = pytest.importorskip('lightgbm')
    return (lightgbm.LGBMClassifier(random_state=0, verbose=-1),
            lambda m, X: m.predict(X, raw_score=True))


def _catboost():
    catboost = pytest.importorskip('catboost')
    return (catboost.CatBoostClassifier(random_state=0, verbose=0,
                                        allow_writing_files=False),
            lambda m, X: m.predict(X, prediction_type='RawFormulaVal'))


BOOSTERS = {'xgboost': _xgboost, 'lightgbm': _lightgbm, 'catboost': _catboost}


def _fit(ensemble, X, y, **kwargs):
    return RuleCOSIClassifier(base_ensemble=ensemble, n_estimators=10,
                              tree_max_depth=3, random_state=0,
                              **kwargs).fit(X, y)


def _score_from_rules(rc, X, n_classes):
    """Sum, over the trees, of the leaf value of the rule covering each
    record. In a multiclass model every tree is read once per class, so the
    k-th rule of a tree that covers a record belongs to class k."""
    n = X.shape[0]
    score = np.zeros((n, n_classes if n_classes > 2 else 1))
    for ruleset in rc.original_rulesets_:
        n_covering = np.zeros(n, dtype=int)
        for rule in ruleset.rules:
            mask = np.asarray(rule.predict(X)[1], dtype=bool)
            if not mask.any():
                continue
            value = np.ravel(np.asarray(rule.logit_score, dtype=float))
            if n_classes == 2:
                score[mask, 0] += value[0]
            else:
                k = n_covering[mask]
                assert (k < n_classes).all()
                rows = np.where(mask)[0]
                score[rows, k] += value[0] if value.size == 1 else value[k]
            n_covering[mask] += 1
        # the rules of a tree cover every record exactly once per class
        assert (n_covering == (n_classes if n_classes > 2 else 1)).all()
    return score


@pytest.mark.parametrize('booster', sorted(BOOSTERS))
@pytest.mark.parametrize('task', ['binary', 'multiclass'])
def test_rules_reproduce_the_scores_of_the_booster(booster, task):
    ensemble, raw_score = BOOSTERS[booster]()
    X, y = _data(task)
    n_classes = len(np.unique(y))
    rc = _fit(ensemble, X, y, estimation_mode='exact')
    from_rules = _score_from_rules(rc, X, n_classes)
    from_booster = np.asarray(raw_score(rc.base_ensemble_, X),
                              dtype=float).reshape(X.shape[0], -1)
    # equal up to a constant per class (the initial score of the booster)
    difference = from_rules - from_booster
    difference -= difference.mean(axis=0)
    assert np.abs(difference).max() < 1e-4


@pytest.mark.parametrize('booster', sorted(BOOSTERS))
@pytest.mark.parametrize('task', ['binary', 'multiclass'])
@pytest.mark.parametrize('mode', ['exact', 'hybrid'])
def test_fit_and_predict(booster, task, mode):
    ensemble, _ = BOOSTERS[booster]()
    X, y = _data(task)
    rc = _fit(ensemble, X, y, estimation_mode=mode)
    proba = rc.predict_proba(X)
    assert proba.shape == (X.shape[0], len(np.unique(y)))
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert set(rc.predict(X)) <= set(np.unique(y))
    # well above the share of the largest class
    assert rc.score(X, y) > 0.8


@pytest.mark.parametrize('booster', sorted(BOOSTERS))
def test_multiclass_rules_predict_the_class_of_their_records(booster):
    """In a multiclass model the class of a rule taken from a tree is the
    class that the ensemble predicts on average for the training records of
    its leaf, so it agrees with the majority class of those records for most
    of the rules."""
    ensemble, _ = BOOSTERS[booster]()
    X, y = _data('multiclass')
    rc = _fit(ensemble, X, y, estimation_mode='exact')
    agree, weight = [], []
    for ruleset in rc.original_rulesets_:
        for rule in ruleset.rules:
            mask = np.asarray(rule.predict(X)[1], dtype=bool)
            if not mask.any():
                continue
            values, counts = np.unique(y[mask], return_counts=True)
            agree.append(np.ravel(rule.y)[0] == values[np.argmax(counts)])
            weight.append(mask.sum())
    assert np.average(agree, weights=weight) > 0.9


@pytest.mark.parametrize('names', ['none', 'list', 'index', 'frame'])
def test_xgboost_accepts_arrays_frames_and_lists_of_names(names):
    ensemble, _ = _xgboost()
    X, y = _data('binary')
    columns = [f'feature_{i}' for i in range(X.shape[1])]
    if names == 'none':
        rc = _fit(ensemble, X, y)
    elif names == 'list':
        rc = _fit(ensemble, X, y, column_names=columns)
    elif names == 'index':
        rc = _fit(ensemble, X, y, column_names=pd.Index(columns))
    else:
        frame = pd.DataFrame(X, columns=columns)
        rc = _fit(ensemble, frame, y, column_names=frame.columns)
    assert len(rc.simplified_ruleset_.rules) > 0
    assert rc.score(X, y) > 0.8
