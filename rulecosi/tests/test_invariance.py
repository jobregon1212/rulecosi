"""Invariance and determinism tests."""
import json
import operator
import pickle
import subprocess
import sys

import numpy as np
import pytest

from rulecosi.rules import Condition, Rule, RuleSet
from rulecosi.tests.conftest import fit, ruleset_key


# The search never depends on the probability estimator or on the
#     inference mode.
@pytest.mark.parametrize('search', ['exact', 'hybrid'])
def test_ruleset_independent_of_probability_settings(case, search):
    base = ruleset_key(fit(case, estimation_mode=search))
    for kw in (dict(tau=0.0), dict(tau=20.0, mix_n0=400.0),
               dict(rule_proba='empirical'), dict(rule_proba='ensemble'),
               dict(rule_proba='mixture'), dict(inference_mode='aggregate')):
        assert ruleset_key(fit(case, estimation_mode=search, **kw)) == base, kw


# Merged candidates never contain two conditions on the same attribute
#     and operator.
@pytest.mark.parametrize('search', ['exact', 'hybrid'])
def test_merge_candidates_are_simplified(case, search, monkeypatch):
    from rulecosi import RuleCOSIClassifier
    seen = []
    orig = RuleCOSIClassifier._combine_rulesets

    def wrapped(self, a, b):
        out = orig(self, a, b)
        seen.extend(out.rules)
        return out
    monkeypatch.setattr(RuleCOSIClassifier, '_combine_rulesets', wrapped)
    fit(case, estimation_mode=search)
    assert seen
    for r in seen:
        keys = [(c[1].att_index, c[1].op.__name__) for c in r.A]
        assert len(keys) == len(set(keys))


# Same ruleset, probabilities and search counts in separate processes
#     (condition hashes differ between processes because they include the
#     operator function's address).
_CHILD = r'''
import sys, pickle, json, numpy as np
sys.path.insert(0, sys.argv[1])
from rulecosi import RuleCOSIClassifier
X, y, ens = pickle.load(open(sys.argv[2], 'rb'))
m = RuleCOSIClassifier(base_ensemble=ens, estimation_mode=sys.argv[3]).fit(X, y)
rules = [[sorted([int(c[1].att_index), c[1].op.__name__, float(c[1].value)] for c in r.A),
          int(np.ravel(r.y)[0])] for r in m.simplified_ruleset_.rules]
proba = {str(k): m.predict_proba(X, proba_kind=k).tolist()
         for k in (None, 'ensemble', 'empirical', 'mixture')}
stats = m.search_stats_
stats.pop('stages')
for it in stats['iterations']:
    for k in [k for k in it if k.startswith('time')]:
        it.pop(k)
print(json.dumps([rules, proba, stats]))
'''


@pytest.mark.parametrize('search', ['exact', 'hybrid'])
def test_same_ruleset_across_processes(case, search, tmp_path):
    import rulecosi, os
    root = os.path.dirname(os.path.dirname(rulecosi.__file__))
    p = tmp_path / 'case.pkl'
    pickle.dump((case['X'], case['y'], case['ens']), open(p, 'wb'))
    outs = set()
    for _ in range(2):
        r = subprocess.run([sys.executable, '-c', _CHILD, root, str(p), search],
                           capture_output=True, text=True, check=True)
        outs.add(r.stdout.strip())
    assert len(outs) == 1


def test_sort_tie_break_on_exact_thresholds():
    """Two rules whose strings coincide (thresholds equal to 3 decimals) are
    ordered by their exact thresholds, whatever their input order."""
    from rulecosi import RuleCOSIClassifier
    c1 = Condition(0, operator.le, 0.12341)
    c2 = Condition(0, operator.le, 0.12342)
    classes = np.array([0, 1])
    r1 = Rule(frozenset({(hash(c1), c1)}), y=np.array([1]), y_class_index=1, classes=classes)
    r2 = Rule(frozenset({(hash(c2), c2)}), y=np.array([1]), y_class_index=1, classes=classes)
    assert r1.str == r2.str
    m = RuleCOSIClassifier()
    m._sorting_list = ['conf', 'cov', 'supp']
    m.sort_by_class = None
    orders = []
    for rules in ([r1, r2], [r2, r1]):
        rs = RuleSet(list(rules), {}, classes=classes)
        m._sort_ruleset(rs)
        orders.append([float(next(iter(r.A))[1].value) for r in rs.rules])
    assert orders[0] == orders[1] == [0.12341, 0.12342]


# _simplify_conditions
def _cond_set(*conds):
    return {(hash(c), c) for c in conds}


@pytest.fixture
def simplifier():
    from rulecosi import RuleCOSIClassifier
    m = RuleCOSIClassifier()
    m._global_condition_map = {}
    return m


def _register(m, *conds):
    for c in conds:
        m._global_condition_map[hash(c)] = c


def test_simplify_keeps_tightest_bounds(simplifier):
    a = Condition(0, operator.gt, 5.0); b = Condition(0, operator.gt, 10.0)
    c = Condition(0, operator.le, 20.0); d = Condition(0, operator.le, 15.0)
    e = Condition(1, operator.le, 3.0)
    _register(simplifier, a, b, c, d, e)
    out = simplifier._simplify_conditions(_cond_set(a, b, c, d, e))
    assert out == frozenset(_cond_set(b, d, e))   # interval (10, 15] and att 1


def test_simplify_is_idempotent_and_keeps_intervals(simplifier):
    a = Condition(2, operator.gt, 1.0); b = Condition(2, operator.le, 4.0)
    _register(simplifier, a, b)
    once = simplifier._simplify_conditions(_cond_set(a, b))
    assert once == frozenset(_cond_set(a, b))
    assert simplifier._simplify_conditions(set(once)) == once


def test_simplify_regression_0_0_2_noop(simplifier):
    """In RuleCOSI+ 0.0.2 the method returned its input unchanged (object-
    array comparison against a tuple matched nothing)."""
    a = Condition(0, operator.gt, 6.5); b = Condition(0, operator.gt, 7.5)
    _register(simplifier, a, b)
    out = simplifier._simplify_conditions(_cond_set(a, b))
    assert len(out) == 1 and next(iter(out))[1].value == 7.5


def test_count_ones_matches_gmpy2():
    from gmpy2 import popcount
    from rulecosi.bitarray_backend import _count_ones
    rng = np.random.RandomState(0)
    for n in (1, 63, 64, 65, 1000, 20000):
        for _ in range(5):
            bits = rng.rand(n) < rng.rand()
            x = int.from_bytes(np.packbits(bits).tobytes(), 'big')
            assert _count_ones(x) == popcount(x) == int(bits.sum())


def test_sort_key_follows_antecedent_changes():
    from rulecosi._rulecosi import _exact_rule_key
    c1 = Condition(0, operator.gt, 1.0)
    c2 = Condition(1, operator.le, 2.0)
    rule = Rule(frozenset({(hash(c1), c1), (hash(c2), c2)}),
                y=np.array([1]), y_class_index=1, classes=np.array([0, 1]))
    first = _exact_rule_key(rule)
    assert _exact_rule_key(rule) is first
    rule.A = frozenset({(hash(c1), c1)})
    assert _exact_rule_key(rule) == (((0, 'gt', 1.0),), '[1]')


@pytest.mark.parametrize('search', ['exact', 'hybrid'])
def test_training_predictions_from_bitsets(case, search, monkeypatch):
    """At every evaluation of the search, the predictions read from the
    coverage bitsets equal those obtained by evaluating the conditions."""
    from rulecosi import RuleCOSIClassifier
    orig = RuleCOSIClassifier._training_predictions
    calls = []

    def checked(self, ruleset):
        pred, covered = orig(self, ruleset)
        ref_pred, ref_covered = ruleset._predict(self.X_)
        assert np.array_equal(covered, ref_covered)
        assert np.array_equal(pred[covered], ref_pred[covered])
        calls.append(len(ruleset.rules))
        return pred, covered
    monkeypatch.setattr(RuleCOSIClassifier, '_training_predictions', checked)
    fit(case, estimation_mode=search)
    assert len(calls) > 2


@pytest.mark.parametrize('n', [1, 7, 8, 9, 64, 1000, 4097])
def test_bool_array_round_trip(n):
    from rulecosi.bitarray_backend import PythonIntArray, BitArray
    rng = np.random.RandomState(n)
    bools = rng.rand(n) < 0.4
    for backend in (PythonIntArray(n, [0, 1]), BitArray(n, [0, 1])):
        arr = backend.get_array(bools)
        assert np.array_equal(backend.get_bool_array(arr), bools)
        assert backend.get_number_ones(arr) == int(bools.sum())
    ones = PythonIntArray(n, [0, 1])
    assert ones.get_bool_array(ones.generate_ones()).all()


def _reference_sequential_covering(model, ruleset):
    """Sequential covering recomputing every rule in every round."""
    rh = model._rule_heuristics
    selected, not_cov, found = [], rh.ones, True
    while (ruleset.rules and rh.bitarray_.get_number_ones(not_cov) > 0
           and found):
        rh.compute_rule_heuristics(ruleset, not_cov)
        model._sort_ruleset(ruleset)
        found = False
        for rule in ruleset:
            ok, not_cov = rh.rule_is_accurate(rule, not_cov_samples=not_cov)
            if ok:
                selected.append(rule)
                ruleset.rules.remove(rule)
                found = True
                break
    return selected


@pytest.mark.parametrize('search', ['exact', 'hybrid'])
@pytest.mark.parametrize('cov_threshold', [0.0, 0.02])
def test_sequential_covering_matches_reference(case, search, cov_threshold,
                                               monkeypatch):
    """Incremental recomputation and dropping rules at or below the coverage
    threshold select the same rules, in the same order, as recomputing every
    rule in every round."""
    import copy
    from rulecosi import RuleCOSIClassifier
    orig = RuleCOSIClassifier._sequential_covering_pruning
    checked = []

    def wrapped(self, ruleset):
        ref = _reference_sequential_covering(self, copy.deepcopy(ruleset))
        orig(self, ruleset)
        assert [_exact_rule_key(r) for r in ruleset.rules] == \
            [_exact_rule_key(r) for r in ref]
        checked.append(len(ref))
    from rulecosi._rulecosi import _exact_rule_key
    monkeypatch.setattr(RuleCOSIClassifier, '_sequential_covering_pruning',
                        wrapped)
    fit(case, estimation_mode=search, cov_threshold=cov_threshold)
    assert checked


def test_y_str_matches_str():
    from rulecosi.rules import _y_str
    for y in (np.array([1]), np.array([0], dtype=np.int32),
              np.array([2.0]), np.array(['class_a']), np.array([True]),
              np.array(['b'], dtype=object), 3):
        assert _y_str(y) == str(y)
        assert _y_str(y) == str(y)
