"""Tests of the search statistics recorded in ``search_stats_``."""
import json

import numpy as np

import pytest

from rulecosi.tests.conftest import fit

REJECTED = ('rejected_coverage', 'rejected_confidence', 'rejected_both')


def _counts_only(stats):
    out = json.loads(json.dumps(stats))
    out.pop('stages')
    for it in out['iterations']:
        for k in [k for k in it if k.startswith('time')]:
            it.pop(k)
    return out


@pytest.mark.parametrize('search', ['exact', 'hybrid'])
def test_stats_are_consistent(case, search):
    model = fit(case, estimation_mode=search)
    st = model.search_stats_
    json.dumps(st)

    assert st['n_rulesets'] == len(model.original_rulesets_)
    assert st['n_rules_extracted'] == [len(rs.rules)
                                       for rs in model.original_rulesets_]
    assert st['initial']['n_rules'] == st['n_rules_extracted'][0]
    assert st['n_rules_final'] == len(model.simplified_ruleset_.rules)
    assert len(st['iterations']) <= st['n_rulesets'] - 1
    if st['stop_reason'] == 'completed':
        assert len(st['iterations']) == st['n_rulesets'] - 1

    evaluated = 0
    prev_kept = st['initial']['metric']
    prev_good = prev_bad = 0
    for it in st['iterations']:
        assert it['pairs'] == it['max_pairs'] == \
            it['n_rules_current'] * it['n_rules_new']
        assert it['pairs'] == (it['empty_antecedent'] + it['bad_cache_hits']
                               + it['zero_coverage']
                               + it['filtered_coverage']
                               + it['filtered_confidence']
                               + it['good_cache_hits']
                               + it['accepted']
                               + sum(it[k] for k in REJECTED))
        assert it['n_rules_combined'] == (it['good_cache_hits']
                                          + it['accepted']
                                          - it['n_duplicates'])
        assert it['n_after_seq_covering'] <= it['n_rules_combined']
        assert it['n_after_generalization'] <= it['n_after_seq_covering']
        assert it['good_set_size'] >= prev_good + it['accepted']
        assert it['bad_set_size'] >= prev_bad
        prev_good, prev_bad = it['good_set_size'], it['bad_set_size']
        if it['skipped']:
            assert it['n_after_generalization'] == 0
            assert not it['combined_kept']
        else:
            assert it['combined_kept'] == (it['metric_combined'] > prev_kept)
        assert it['metric_kept'] >= prev_kept
        prev_kept = it['metric_kept']
        evaluated += (it['good_cache_hits'] + it['accepted']
                      + sum(it[k] for k in REJECTED))

    assert evaluated == model.n_combinations_
    if search == 'exact':
        assert st['totals']['filtered_coverage'] == 0
        assert st['totals']['filtered_confidence'] == 0
    for k, v in st['totals'].items():
        assert v == sum(it[k] for it in st['iterations'])
    for stage in st['stages'].values():
        assert stage['wall'] >= 0 and stage['cpu'] >= 0


def test_statistics_calls_counted(case, monkeypatch):
    """Candidates whose statistics are computed equal the pairs minus those
    with an empty antecedent or found in the bad set."""
    from rulecosi.rule_heuristics_prob import RuleHeuristicsProb
    calls = []
    orig = RuleHeuristicsProb.combine_heuristics

    def wrapped(self, *a, **kw):
        calls.append(1)
        return orig(self, *a, **kw)
    monkeypatch.setattr(RuleHeuristicsProb, 'combine_heuristics', wrapped)
    st = fit(case).search_stats_
    tot = st['totals']
    assert len(calls) == (tot['pairs'] - tot['empty_antecedent']
                          - tot['bad_cache_hits'])


def test_filter_rejections_tagged(case):
    """In hybrid mode, candidates rejected by the approximate filter are
    counted as filtered, not as zero coverage."""
    from rulecosi.rule_heuristics_prob import RuleHeuristicsProb
    st = fit(case, estimation_mode='hybrid', conf_threshold=0.9).search_stats_
    assert st['totals']['filtered_confidence'] > 0
    rh = RuleHeuristicsProb(X=case['X'], y=case['y'],
                            classes_=np.unique(case['y']),
                            condition_map={}, cov_threshold=0.0,
                            conf_threshold=0.5)
    d = rh._empty_combine_dict(frozenset(), np.zeros(2), 'coverage')
    assert d['cov'] == 0 and d['rejected_by'] == 'coverage'


def test_rejections_split_by_threshold(case):
    st = fit(case, estimation_mode='exact', conf_threshold=0.95).search_stats_
    assert st['totals']['rejected_confidence'] > 0
    st = fit(case, estimation_mode='exact', cov_threshold=0.2).search_stats_
    assert (st['totals']['rejected_coverage']
            + st['totals']['rejected_both']) > 0


@pytest.mark.parametrize('search', ['exact', 'hybrid'])
def test_counts_independent_of_probability_settings(case, search):
    base = _counts_only(fit(case, estimation_mode=search).search_stats_)
    for kw in (dict(rule_proba='empirical'), dict(rule_proba='mixture'),
               dict(tau=20.0, mix_n0=400.0)):
        other = _counts_only(fit(case, estimation_mode=search,
                                 **kw).search_stats_)
        assert other == base, kw


def test_counts_reset_between_fits(case):
    from rulecosi import RuleCOSIClassifier
    model = RuleCOSIClassifier(base_ensemble=case['ens'], conf_threshold=0.5,
                               cov_threshold=0.0, c=0.25)
    first = _counts_only(model.fit(case['X'], case['y']).search_stats_)
    second = _counts_only(model.fit(case['X'], case['y']).search_stats_)
    assert first == second


def test_hybrid_discards_empty_intersections(case):
    """Every candidate hybrid keeps in the good set covers at least one
    training record, and empty intersections are counted as zero coverage."""
    from rulecosi.rule_heuristics import RuleHeuristics
    model = fit(case, estimation_mode='hybrid')
    assert model.search_stats_['totals']['zero_coverage'] > 0
    rh = model._rule_heuristics
    for rule in model._good_combinations:
        d, _ = RuleHeuristics.get_conditions_heuristics(rh, rule.A)
        assert d['cov_count'] > 0


def test_sequential_covering_is_exact():
    import pytest as _pytest
    from rulecosi._rulecosi import _resolve_estimation_mode
    with _pytest.raises(ValueError):
        _resolve_estimation_mode('approx')
    with _pytest.raises(ValueError):
        _resolve_estimation_mode({'merge_filter': 'approx',
                                  'merge_score': 'approx',
                                  'pessimistic': 'approx',
                                  'seq_covering': 'approx'})
    assert _resolve_estimation_mode('hybrid')['seq_covering'] == 'exact'
