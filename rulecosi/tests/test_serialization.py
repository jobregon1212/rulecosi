"""JSON round trip of fitted rulesets."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from rulecosi.rules import RuleSet
from rulecosi.tests.conftest import fit, make_ensemble, ruleset_key

KINDS = (None, 'ensemble', 'empirical', 'mixture')


def _assert_same_predictions(model, loaded, X):
    assert np.array_equal(model.predict(X), loaded.predict(X))
    for kind in KINDS:
        assert np.array_equal(model.predict_proba(X, proba_kind=kind),
                              loaded.predict_proba(X, proba_kind=kind)), kind


@pytest.mark.parametrize('search', ['exact', 'hybrid'])
@pytest.mark.parametrize('inference_mode', ['decision_list', 'aggregate'])
def test_round_trip_predictions(case, search, inference_mode):
    model = fit(case, estimation_mode=search, inference_mode=inference_mode)
    loaded = RuleSet.from_json(model.simplified_ruleset_.to_json())
    assert loaded.inference_mode == inference_mode
    _assert_same_predictions(model, loaded, case['X'])


def test_round_trip_preserves_rules(case):
    model = fit(case, estimation_mode='hybrid')
    rs = model.simplified_ruleset_
    d = rs.to_dict()
    loaded = RuleSet.from_dict(json.loads(json.dumps(d)))
    assert loaded.to_dict() == d

    class Holder:
        simplified_ruleset_ = loaded
    assert ruleset_key(Holder) == ruleset_key(model)
    for r0, r1 in zip(rs.rules, loaded.rules):
        assert r0.str == r1.str
        assert r0.class_index == r1.class_index
        assert (r0.cov, r0.conf, r0.supp) == (r1.cov, r1.conf, r1.supp)
        assert set(r0.proba_) == set(r1.proba_)
    assert set(loaded.condition_map) == {cid for r in loaded.rules
                                         for cid, _ in r.A}


def test_file_round_trip(case, tmp_path):
    model = fit(case)
    path = tmp_path / 'ruleset.json'
    text = model.simplified_ruleset_.to_json(path=str(path), indent=2)
    assert path.read_text(encoding='utf-8') == text
    loaded = RuleSet.from_json(str(path))
    _assert_same_predictions(model, loaded, case['X'])


def test_load_in_another_process(case, tmp_path):
    """Condition ids differ between processes; a ruleset written by one
    process predicts the same in another."""
    model = fit(case, estimation_mode='hybrid')
    rs_path = tmp_path / 'ruleset.json'
    x_path = tmp_path / 'X.npy'
    out_path = tmp_path / 'proba.npy'
    model.simplified_ruleset_.to_json(path=str(rs_path))
    np.save(x_path, case['X'])
    code = ("import numpy as np; from rulecosi.rules import RuleSet; "
            f"rs = RuleSet.from_json({str(rs_path)!r}); "
            f"X = np.load({str(x_path)!r}); "
            "np.save(" + repr(str(out_path)) + ", np.stack("
            "[rs.predict_proba(X, proba_kind=k) for k in "
            "(None, 'ensemble', 'empirical', 'mixture')]))")
    import rulecosi
    env = dict(os.environ)
    root = os.path.dirname(os.path.dirname(os.path.abspath(rulecosi.__file__)))
    env['PYTHONPATH'] = os.pathsep.join(
        p for p in (root, env.get('PYTHONPATH')) if p)
    subprocess.run([sys.executable, '-c', code], check=True, env=env)
    expected = np.stack([model.predict_proba(case['X'], proba_kind=k)
                         for k in KINDS])
    assert np.array_equal(np.load(out_path), expected)


def test_string_labels():
    from rulecosi import RuleCOSIClassifier
    from sklearn.datasets import load_wine
    X, y = load_wine(return_X_y=True)
    y = np.array(['class_a', 'class_b', 'class_c'])[y]
    ens = make_ensemble('RF', X, y)
    model = RuleCOSIClassifier(base_ensemble=ens, conf_threshold=0.5,
                               c=0.25).fit(X, y)
    loaded = RuleSet.from_json(model.simplified_ruleset_.to_json())
    _assert_same_predictions(model, loaded, X)


def test_rejects_other_json():
    with pytest.raises(ValueError):
        RuleSet.from_json('{"rules": []}')
