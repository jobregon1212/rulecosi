import numpy as np
from pathlib import Path

import pytest

# RuleLat needs the optional packages graphviz and concepts; skip otherwise.
pytest.importorskip("graphviz")
pytest.importorskip("concepts")

from rulecosi.rulelat import build_rulelat, render_rulelat, save_rulelat, RuleLatConfig


class DummyRule:
    def __init__(self, A, y, cov, conf, supp, n_samples):
        self.A = A
        self.y = np.array([y])
        self.cov = cov
        self.conf = conf
        self.supp = supp
        self.n_samples = np.asarray(n_samples)

    def __repr__(self):
        return f"DummyRule(A={self.A}, y={self.y})"


class DummyRuleSet:
    def __init__(self, rules, condition_map, classes=None):
        self.rules = rules
        self.condition_map = condition_map
        self.classes = np.array([0, 1]) if classes is None else np.asarray(classes)

    def ordered_by_rule_condition_map(self):
        ordered_cond_map = {}
        for rule in self.rules:
            ordered_cond_map.update({
                k: v for k, v in sorted(rule.A, key=lambda item: str(item[1]))
            })
        return ordered_cond_map


class DummyEstimator:
    def __init__(self):
        cond1 = ("x1 <= 1.5", "x1 <= 1.5")
        cond2 = ("x2 > 0.2", "x2 > 0.2")
        cond3 = ("x3 <= 3.1", "x3 <= 3.1")

        self.simplified_ruleset_ = DummyRuleSet(
            rules=[
                DummyRule(
                    A=[(1, cond1[1]), (2, cond2[1])],
                    y=0,
                    cov=0.40,
                    conf=0.90,
                    supp=0.36,
                    n_samples=[36, 4],
                ),
                DummyRule(
                    A=[(1, cond1[1]), (3, cond3[1])],
                    y=1,
                    cov=0.20,
                    conf=0.80,
                    supp=0.16,
                    n_samples=[4, 16],
                ),
                DummyRule(
                    A=[],
                    y=1,
                    cov=0.40,
                    conf=0.60,
                    supp=0.24,
                    n_samples=[16, 24],
                ),
            ],
            condition_map={
                1: cond1[1],
                2: cond2[1],
                3: cond3[1],
            },
            classes=np.array([0, 1]),
        )
        self.classes_ = np.array([0, 1])
        self.y_ = np.array([0] * 56 + [1] * 44)


def test_build_rulelat_full():
    est = DummyEstimator()
    artifacts = build_rulelat(est)

    assert artifacts.dot is not None
    assert len(artifacts.active_rule_ids) == 3
    assert "rd" in artifacts.active_rule_ids


def test_build_rulelat_class_specific():
    est = DummyEstimator()
    artifacts = build_rulelat(est, class_of_interest=1)

    assert len(artifacts.active_rule_ids) == 2
    assert "rd" in artifacts.active_rule_ids
    assert "r2" in artifacts.active_rule_ids


def test_render_rulelat_returns_graphviz_object():
    est = DummyEstimator()
    dot = render_rulelat(est)

    assert hasattr(dot, "source")
    assert "cov=" in dot.source


def test_save_rulelat_png(tmp_path):
    est = DummyEstimator()
    out = save_rulelat(est, tmp_path / "rulelat_test", format="png")

    assert isinstance(out, Path)
    assert out.suffix == ".png"


def test_save_rulelat_pdf(tmp_path):
    est = DummyEstimator()
    out = save_rulelat(est, tmp_path / "rulelat_test_pdf", format="pdf")

    assert isinstance(out, Path)
    assert out.suffix == ".pdf"


def test_save_rulelat_svg(tmp_path):
    est = DummyEstimator()
    out = save_rulelat(est, tmp_path / "rulelat_test_svg", format="svg")

    assert isinstance(out, Path)
    assert out.suffix == ".svg"


def test_save_rulelat_uses_config_format_when_format_not_passed(tmp_path):
    est = DummyEstimator()
    cfg = RuleLatConfig(format="pdf")
    out = save_rulelat(est, tmp_path / "rulelat_cfg_pdf", config=cfg)

    assert isinstance(out, Path)
    assert out.suffix == ".pdf"