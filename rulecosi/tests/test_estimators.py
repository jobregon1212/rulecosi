"""Estimator tests (RCProb Eq. 4, 8-11, 13-15; probability kinds).

Each expected value is computed directly from the data, independently of
the code path under test.
"""
import numpy as np
import pytest

from rulecosi.tests.conftest import covered_mask, fit

FLOOR = 1e-12


def _floor(v):
    v = np.clip(np.asarray(v, dtype=float), FLOOR, 1.0)
    return v / v.sum()


def _some_condition_ids(model, k=5):
    ids = sorted(model._global_condition_map)[:k]
    return ids


# Smoothed prior (Eq. 10) and atomic likelihood (Eq. 11)
@pytest.mark.parametrize('eta', [0.5, 1.0])
def test_smoothed_prior_and_likelihood(case, eta):
    m = fit(case, estimation_mode='hybrid', nb_alpha=eta, tau=5.0)
    h = m._rule_heuristics
    X, y = case['X'], case['y']
    classes = np.unique(y)
    C, n = len(classes), len(y)
    N_y = np.array([(y == c).sum() for c in classes], dtype=float)
    np.testing.assert_allclose(np.exp(h._log_prior), (N_y + eta) / (n + C * eta),
                               rtol=1e-12)
    for cid in _some_condition_ids(m):
        cond = m._global_condition_map[cid]
        sat = cond.satisfies_array(X)
        N_ay = np.array([(sat & (y == c)).sum() for c in classes], dtype=float)
        expected = (N_ay + eta) / (N_y + 2 * eta)
        np.testing.assert_allclose(np.exp(h._get_log_p_cond_given_y(cid)),
                                   expected, rtol=1e-12)


# Naive Bayes posterior (Eq. 8) and evidence reuse at merge (Eq. 17)
def test_nb_posterior_and_evidence_reuse(case):
    m = fit(case, estimation_mode='hybrid', tau=5.0)
    h = m._rule_heuristics
    rs = m.original_rulesets_
    r1, r2 = rs[0].rules[0], rs[1].rules[-1]
    d1, _ = h.get_conditions_heuristics(r1.A)
    d2, _ = h.get_conditions_heuristics(r2.A)
    merged = m._simplify_conditions(set(r1.A | r2.A))
    ids = frozenset(int(c[0]) for c in merged)
    d = h.combine_heuristics(d1, d2, cond_ids=ids)
    direct = sum(h._get_log_p_cond_given_y(i) for i in ids)
    np.testing.assert_allclose(d['nb_evidence'], direct, rtol=1e-10, atol=1e-12)
    # Eq. 8: posterior proportional to prior times the likelihoods
    post = np.exp(h._log_prior + direct)
    post /= post.sum()
    np.testing.assert_allclose(h._softmax(h._log_prior + d['nb_evidence']),
                               post, rtol=1e-10)


def test_evidence_excludes_redundant_conditions():
    """A merge producing x>5 and x>10 keeps only x>10 and counts its
    evidence once."""
    from rulecosi.rules import Condition
    import operator
    from rulecosi.tests.conftest import _data, make_ensemble
    X, y = _data('binary')
    case = dict(X=X, y=y, ens=make_ensemble('RF', X, y))
    m = fit(case, estimation_mode='hybrid', tau=5.0)
    h = m._rule_heuristics
    att = 0
    lo, hi = np.percentile(X[:, att], [30, 60])
    c_lo, c_hi = Condition(att, operator.gt, lo), Condition(att, operator.gt, hi)
    for c in (c_lo, c_hi):
        m._global_condition_map[hash(c)] = c
        h.condition_map[hash(c)] = c
    h._cond_cov_dict = h._compute_condition_bit_sets()
    A1, A2 = {(hash(c_lo), c_lo)}, {(hash(c_hi), c_hi)}
    d1, _ = h.get_conditions_heuristics(A1)
    d2, _ = h.get_conditions_heuristics(A2)
    merged = m._simplify_conditions(set(A1 | A2))
    assert merged == frozenset(A2)
    d = h.combine_heuristics(d1, d2, cond_ids=frozenset([hash(c_hi)]))
    np.testing.assert_allclose(d['nb_evidence'],
                               h._get_log_p_cond_given_y(hash(c_hi)), rtol=1e-12)


# Ensemble-informed m-estimate (Eq. 13) with tau_r = min(tau, N_r)
def test_m_estimate_cap_and_tau_zero(case):
    m = fit(case, estimation_mode='hybrid', tau=5.0)
    h = m._rule_heuristics
    K = len(np.unique(case['y']))
    q = np.linspace(1, 2, K); q = q / q.sum()
    counts = np.zeros(K); counts[0] = 2.0          # N_r = 2 < tau
    got = h._m_estimate(counts, prior=q)
    np.testing.assert_allclose(got, (counts + 2.0 * q) / (2.0 + 2.0), atol=1e-11)
    counts = np.arange(1, K + 1, dtype=float) * 10  # N_r > tau
    got = h._m_estimate(counts, prior=q)
    np.testing.assert_allclose(got, (counts + 5.0 * q) / (counts.sum() + 5.0),
                               atol=1e-11)
    h.tau = 0.0
    np.testing.assert_allclose(h._m_estimate(counts, prior=q),
                               counts / counts.sum(), atol=1e-12)


# Support-adaptive weight (Eq. 14)
def test_mix_lambda(case):
    m = fit(case, estimation_mode='hybrid', tau=5.0, mix_n0=50.0)
    h = m._rule_heuristics
    assert h._mix_lambda(50.0) == pytest.approx(0.5)
    assert h._mix_lambda(150.0) == pytest.approx(0.75)
    h.mix_n0 = 0.0
    assert h._mix_lambda(3.0) == 1.0


# Stored probability kinds on the final rules
@pytest.mark.parametrize('search', ['exact', 'hybrid'])
def test_probability_kinds_on_final_rules(case, search):
    m = fit(case, estimation_mode=search, tau=5.0, mix_n0=50.0)
    h = m._rule_heuristics
    X, y = case['X'], case['y']
    classes = np.unique(y)
    ens_p = m.base_ensemble_.predict_proba(X)
    for r in m.simplified_ruleset_.rules:
        if len(r.A) == 0:
            for k in ('ensemble', 'empirical', 'mixture'):
                np.testing.assert_array_equal(r.get_proba(k), r.class_dist)
            assert r.class_dist.min() >= FLOOR * (1 - 1e-9)
            continue
        mask = covered_mask(r, X)
        N_ry = np.array([(y[mask] == c).sum() for c in classes], dtype=float)
        N_r = N_ry.sum()
        assert N_r > 0
        # empirical: N_{r,y} / N_r (Eq. 4 for every class), floored
        np.testing.assert_allclose(r.get_proba('empirical'), _floor(N_ry / N_r),
                                   atol=1e-12)
        # q_r: mean ensemble prediction over the covered records
        q = ens_p[mask].mean(axis=0)
        np.testing.assert_allclose(r.local_class_dist, q, atol=1e-12)
        # mixture (Eq. 13-15)
        ids = frozenset(int(c[0]) for c in r.A)
        nb = np.exp(h._log_prior + sum(h._get_log_p_cond_given_y(i) for i in ids))
        nb /= nb.sum()
        tau_r = min(5.0, N_r)
        pe = (N_ry + tau_r * q) / (N_r + tau_r)
        lam = N_r / (N_r + 50.0)
        np.testing.assert_allclose(r.get_proba('mixture'),
                                   _floor(lam * nb + (1 - lam) * pe), atol=1e-9)
        # ensemble: the vector set by extraction and averaging (RC+ r.p)
        np.testing.assert_allclose(r.get_proba('ensemble'),
                                   _floor(r.ens_class_dist), atol=1e-12)
        for k in ('ensemble', 'empirical', 'mixture'):
            v = r.get_proba(k)
            assert v.min() >= FLOOR * 0.999 and abs(v.sum() - 1) < 1e-12


def test_rule_proba_resolution(case):
    assert fit(case, estimation_mode='exact').rule_proba_ == 'ensemble'
    assert fit(case, estimation_mode='hybrid').rule_proba_ == 'mixture'
    assert fit(case, estimation_mode='exact', rule_proba='empirical').rule_proba_ == 'empirical'
    with pytest.raises(ValueError):
        fit(case, estimation_mode='exact', rule_proba='other')


@pytest.mark.parametrize('search', ['exact', 'hybrid'])
def test_switching_kind_equals_refit(case, search):
    from rulecosi.tests.conftest import ruleset_key
    base = fit(case, estimation_mode=search, tau=5.0)
    X = case['X']
    for k in ('ensemble', 'empirical', 'mixture'):
        other = fit(case, estimation_mode=search, tau=5.0, rule_proba=k)
        assert ruleset_key(other) == ruleset_key(base)
        np.testing.assert_allclose(other.predict_proba(X),
                                   base.predict_proba(X, proba_kind=k), atol=1e-12)


# Most probable class of the stated vector versus the consequent
@pytest.mark.parametrize('search', ['exact', 'hybrid'])
def test_most_probable_class_matches_consequent(case, search):
    m = fit(case, estimation_mode=search, tau=5.0)
    mismatches = {}
    for r in m.simplified_ruleset_.rules:
        if len(r.A) == 0:
            continue
        for k in ('ensemble', 'empirical', 'mixture'):
            if int(np.argmax(r.get_proba(k))) != int(r.class_index):
                mismatches[k] = mismatches.get(k, 0) + 1
    # conf_threshold = 0.5 guarantees it for the empirical vector
    assert 'empirical' not in mismatches
    if mismatches:
        import warnings
        warnings.warn(f'rules whose most probable class differs from the '
                      f'consequent: {mismatches}')


# Multiclass GBM raw rules: vector = ensemble mean over the leaf's records
def test_gbm_multiclass_leaf_vectors():
    from rulecosi.rule_extraction import RuleExtractorFactory
    from rulecosi.tests.conftest import _data, make_ensemble
    X, y = _data('multiclass')
    ens = make_ensemble('GBM', X, y)
    ex = RuleExtractorFactory.get_rule_extractor(ens, None, np.unique(y), X, y, 1e-6)
    rulesets, _ = ex.extract_rules()
    P = ens.predict_proba(X)
    for t, (rs, trees) in enumerate(zip(rulesets, ens.estimators_)):
        i = 0
        for tree in trees:
            leaves = tree.apply(X.astype(np.float32))
            for node in np.where(tree.tree_.children_left == -1)[0]:
                r = rs.rules[i]; i += 1
                expected = P[leaves == node].mean(axis=0)
                np.testing.assert_allclose(r.ens_class_dist, expected, atol=1e-12)
                assert int(r.class_index) == int(np.argmax(expected))
