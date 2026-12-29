"""Reproduction checks of the external methods against their sources.

inTrees and SIRUS: the bridges give the same result as the packages' own
documented pipelines called directly in R, and the Python side applies the
returned rules exactly as the packages do. DefragTrees: the vendored file is
the upstream file plus the two marked patches, the upstream sklearn example
reproduces its documented result, and the rule list predicts as
DefragModel.predict. Venn-Abers: the package's (p0, p1) equal an independent
implementation of the inductive Venn-Abers predictor (Vovk and Petej, 2014).
"""
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import load_iris, make_classification
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression

from rcprob_exp import fits
from rcprob_exp.simple_rules import RuleList, covers, parse_r_condition

R_DIR = Path(fits.__file__).resolve().parent / 'r'
needs_r = pytest.mark.skipif(shutil.which('Rscript') is None, reason='R not installed')


def _r(code, cwd):
    script = Path(cwd) / 'check.R'
    script.write_text(code)
    res = subprocess.run(['Rscript', '--vanilla', str(script)], capture_output=True, text=True, cwd=cwd)
    assert res.returncode == 0, res.stderr[-3000:]
    return res.stdout


def _data(n_classes, seed=0):
    X, y = make_classification(n_samples=400, n_features=6, n_informative=4, n_redundant=0,
                               n_classes=n_classes, n_clusters_per_class=1, random_state=seed)
    return X, y


CFG = {'max_decay': 0.05, 'type_decay': 2, 'min_freq': 0.01, 'max_length': 6}


# ---------------------------------------------------------------- inTrees

@needs_r
def test_intrees_bridge_equals_documented_pipeline_on_rf2list(tmp_path):
    """The package's README example (RRF on iris, RF2List), run directly and
    through the bridge from the treeList written in the bridge's CSV format."""
    out = _r(f'''
suppressPackageStartupMessages({{library(RRF); library(inTrees); library(jsonlite)}})
set.seed(1)
X <- as.matrix(iris[, 1:4]); colnames(X) <- NULL; target <- iris[, "Species"]
target <- as.factor(as.integer(target) - 1L)
rf <- RRF(X, target, ntree = 30)
treeList <- RF2List(rf)
rows <- do.call(rbind, lapply(seq_len(treeList$ntree), function(i) cbind(i, treeList$list[[i]])))
colnames(rows) <- c("tree", "left", "right", "var", "point", "status", "prediction")
write.csv(rows, "trees.csv", row.names = FALSE)
write.table(X, "X.csv", sep = ",", row.names = FALSE, col.names = FALSE)
writeLines(as.character(target), "y.csv")
set.seed(7)
invisible(capture.output({{
  ruleExec <- unique(extractRules(treeList, X, ntree = treeList$ntree, maxdepth = 6, random = FALSE))
  ruleMetric <- getRuleMetric(ruleExec, X, target)
  ruleMetric <- unique(pruneRule(ruleMetric, X, target, maxDecay = 0.05, typeDecay = 2))
  ruleMetric <- selectRuleRRF(ruleMetric, X, target)
  learner <- buildLearner(ruleMetric, X, target, minFreq = 0.01)
}}))
write(toJSON(lapply(seq_len(nrow(learner)), function(i) list(condition = learner[i, "condition"],
      pred = learner[i, "pred"])), auto_unbox = TRUE), "direct.json")
''', tmp_path)
    subprocess.run(['Rscript', '--vanilla', str(R_DIR / 'intrees_bridge.R'), str(tmp_path),
                    '0.05', '2', '0.01', '6', '7'], check=True, capture_output=True)
    direct = json.loads((tmp_path / 'direct.json').read_text())
    bridge = json.loads((tmp_path / 'learner.json').read_text())
    assert [(r['condition'], r['pred']) for r in direct] == [(r['condition'], r['pred']) for r in bridge]
    assert len(direct) > 2


@needs_r
@pytest.mark.parametrize('n_classes', [2, 3])
@pytest.mark.parametrize('kind', ['RF', 'GBM'])
def test_intrees_rule_list_predicts_as_apply_learner(n_classes, kind):
    X, y = _data(n_classes)
    ens = fits.make_ensemble(kind, 20, 3, 0).fit(X[:300], y[:300])
    rl, r_pred = fits.intrees_rules(X[:300], y[:300], ens, CFG, 3, X_eval=X[300:])
    assert np.array_equal(rl.predict(X[300:]), np.array(r_pred, dtype=int))


@needs_r
def test_tree_export_reads_the_same_paths_as_sklearn(tmp_path):
    """Full-length rules extracted by inTrees from one exported sklearn tree
    cover exactly the records of each leaf."""
    X, y = _data(3, seed=2)
    ens = RandomForestClassifier(n_estimators=1, max_depth=5, random_state=0).fit(X, y)
    np.savetxt(tmp_path / 'X.csv', X, delimiter=',', fmt='%.17g')
    np.savetxt(tmp_path / 'trees.csv', fits._tree_list_rows(ens), delimiter=',', fmt='%.17g',
               header='tree,left,right,var,point,status,prediction', comments='')
    _r('''
suppressPackageStartupMessages(library(inTrees))
X <- as.matrix(read.csv("X.csv", header = FALSE)); colnames(X) <- NULL
f <- read.csv("trees.csv")
m <- as.matrix(f[, c("left", "right", "var", "point", "status", "prediction")])
colnames(m) <- c("left daughter", "right daughter", "split var", "split point", "status", "prediction")
invisible(capture.output(r <- extractRules(list(ntree = 1, list = list(m)), X, ntree = 1, maxdepth = 100)))
writeLines(r[, "condition"], "conds.txt")
''', tmp_path)
    leaves = ens.estimators_[0].apply(X)
    leaf_masks = {tuple(np.flatnonzero(leaves == l)) for l in np.unique(leaves)}
    rule_masks = {tuple(np.flatnonzero(covers(parse_r_condition(c), X)))
                  for c in (tmp_path / 'conds.txt').read_text().splitlines()}
    assert rule_masks == leaf_masks


# ---------------------------------------------------------------- DefragTrees

UPSTREAM_SHA256 = 'a57af3a0b5e6276f40ab61f41af70a20ca810585e81477fec9de566402dc088e'


def test_vendored_defragtrees_is_upstream_plus_marked_patches():
    src = (Path(fits.__file__).resolve().parent / 'defragTrees.py').read_text()
    body = src.split('\n', 4)[4]                     # drop the 4-line provenance header
    body = body.replace('        rule = np.array(rule, dtype=object)[idx].tolist()  '
                        '# PATCH: ragged list, numpy >= 1.24',
                        '        rule = np.array(rule)[idx].tolist()')
    body = body.replace('        pass  # PATCH: progress print removed',
                        "        print('[Seed %3d] TrainingError = %.2f, K = %d' "
                        "% (self.seed_, self.err_, self.K_))")
    assert hashlib.sha256(body.encode()).hexdigest() == UPSTREAM_SHA256


def test_defragtrees_upstream_sklearn_example():
    """example/example_sklearn.py of the upstream repository: data from
    example_data.py (seed 0), GradientBoostingClassifier(min_samples_leaf=10),
    Kmax 10, FAB. Documented result: test error 0.106 with five rules that
    recover the XOR quadrants (the label noise is 10%)."""
    from rcprob_exp.defragTrees import DefragModel
    np.random.seed(0)
    num, dim = 1000, 2
    Xtr = np.random.rand(num, dim)
    ytr = np.logical_xor(np.logical_xor(Xtr[:, 0] > 0.5, Xtr[:, 1] > 0.5), np.random.rand(num) > 0.9)
    Xte = np.random.rand(num, dim)
    yte = np.logical_xor(np.logical_xor(Xte[:, 0] > 0.5, Xte[:, 1] > 0.5), np.random.rand(num) > 0.9)
    ytr, yte = ytr.astype(float), yte.astype(float)
    forest = GradientBoostingClassifier(min_samples_leaf=10, random_state=0).fit(Xtr, ytr)
    splitter = DefragModel.parseSLtrees(forest)
    mdl = DefragModel(modeltype='classification', maxitr=100, qitr=0, tol=1e-6, restart=20, verbose=0)
    mdl.fit(Xtr, ytr, splitter, 10, fittype='FAB')
    err, cover, _ = mdl.evaluate(Xte, yte)
    assert 0.08 <= err <= 0.13 and cover >= 0.95
    assert 3 <= len(mdl.rule_) <= 10


@pytest.mark.parametrize('n_classes', [2, 3])
def test_defrag_rule_list_predicts_as_its_rules(n_classes):
    """The rule list predicts as RuleModel.predict, the library's decision
    list over the printed rules (rule_, pred_, pred_default_). DefragModel
    overrides predict with the posterior of its probabilistic model, which
    is not what the printed rules say; the rules are what is evaluated here,
    as in the submission."""
    from rcprob_exp.defragTrees import RuleModel
    X, y = _data(n_classes, seed=1)
    ens = RandomForestClassifier(n_estimators=20, max_depth=3, random_state=0).fit(X[:300], y[:300])
    rl = fits.defrag_rules(X[:300], y[:300], ens, {'kmax': 10, 'maxitr': 100}, 5)
    assert np.array_equal(rl.predict(X[300:]), RuleModel.predict(rl.model, X[300:]).astype(int))


# ---------------------------------------------------------------- SIRUS

@needs_r
def test_sirus_bridge_equals_documented_example(tmp_path):
    """The package's example (iris, class 1 = setosa... here versicolor so the
    problem is not trivially separable), called directly and through the bridge."""
    X = load_iris().data
    y = (load_iris().target == 1).astype(int)
    cfg = {'num_rule': 10, 'q': 10}
    probas, rules = fits.sirus_proba(X[::2], y[::2], cfg, 11, ['a', 'b', 'c', 'd'], {'t': X[1::2]})
    np.savetxt(tmp_path / 'X.csv', X, delimiter=',', fmt='%.17g')
    np.savetxt(tmp_path / 'y.csv', y, fmt='%d')
    _r('''
suppressPackageStartupMessages(library(sirus))
X <- read.csv("X.csv", header = FALSE); colnames(X) <- paste0("v", 0:3)
y <- scan("y.csv", quiet = TRUE)
tr <- seq(1, nrow(X), 2); te <- seq(2, nrow(X), 2)
m <- sirus.fit(X[tr, ], y[tr], type = "classif", num.rule = 10, q = 10, num.threads = 1,
               verbose = FALSE, seed = 11)
writeLines(format(sirus.predict(m, X[te, ]), digits = 17), "direct.txt")
''', tmp_path)
    direct = np.loadtxt(tmp_path / 'direct.txt')
    assert np.array_equal(probas['t'], direct)
    assert 1 <= len(rules['rules']) <= 10
    assert 'a' in rules['text'] or 'b' in rules['text'] or 'c' in rules['text'] or 'd' in rules['text']


# ---------------------------------------------------------------- Venn-Abers

def _ivap(cal_scores, cal_y, s):
    """Inductive Venn-Abers predictor by definition: isotonic regression on
    the calibration scores plus the test score with label 0, then with label 1."""
    out = []
    for label in (0, 1):
        xs = np.append(cal_scores, s)
        ys = np.append(cal_y, label)
        iso = IsotonicRegression(out_of_bounds='clip').fit(xs, ys)
        out.append(float(iso.predict([s])[0]))
    return out


def test_venn_abers_package_matches_definition():
    from rcprob_exp.calibration import venn_abers
    rng = np.random.default_rng(0)
    s_cal = rng.random(200)
    y_cal = (rng.random(200) < s_cal ** 2).astype(int)
    s_test = np.round(rng.random(25), 3)
    P_cal = np.column_stack([1 - s_cal, s_cal])
    P_test = np.column_stack([1 - s_test, s_test])
    P, extra = venn_abers(P_cal, y_cal, P_test, 2)
    ref = np.array([_ivap(s_cal, y_cal, s) for s in s_test])
    assert np.allclose(extra['p0'], ref[:, 0], atol=1e-9)
    assert np.allclose(extra['p1'], ref[:, 1], atol=1e-9)
    assert np.allclose(P[:, 1], ref[:, 1] / (1 - ref[:, 0] + ref[:, 1]), atol=1e-9)
