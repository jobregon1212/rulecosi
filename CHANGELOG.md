# Changelog

The format follows Keep a Changelog; versions follow Semantic Versioning.

## [0.1.2] - 2026-12-30

Fixes for the optional ensembles (XGBoost, LightGBM and CatBoost). The results with random forests, bagging and the gradient boosting of scikit-learn are unchanged, and so are the binary results with LightGBM and CatBoost.

### Fixed
- XGBoost: fitting failed unless the data were a pandas DataFrame. Arrays, DataFrames and lists of column names are accepted.
- XGBoost: thresholds are compared in single precision, as XGBoost does, so a record whose value equals a threshold follows the same branch as in the tree.
- CatBoost, multiclass: fitting failed, and the leaf values of a tree were read in the wrong order. The values of each class are read from `leaf_values[leaf * n_classes + class]`, and the dictionary of the model is no longer modified.
- Multiclass XGBoost, LightGBM and CatBoost: the probability vector and the class of a rule taken from a tree are the ensemble's mean prediction over the training records of its leaf, as already done for the gradient boosting of scikit-learn in 0.0.3. Before, a leaf with a negative score received an arbitrary class.

### Added
- Tests of the optional ensembles (`rulecosi/tests/test_optional_ensembles.py`): the rules extracted from every tree reproduce the raw scores of the booster, for binary and multiclass problems. The tests workflow installs XGBoost, LightGBM and CatBoost.

### Changed
- The README is written in Markdown (`README.md` replaces `README.rst`), because PyPI currently shows reStructuredText descriptions as plain text.
- Package metadata: author, keywords, the minimum versions of the required packages (numpy 1.22.3, scipy 1.8.0, scikit-learn 1.0.2, pandas 1.4.1, bitarray 2.5.1, with which the tests pass), and the new address of the laboratory page.

## [0.1.1] - 2026-12-30

First release on PyPI (`pip install rulecosi`). No change in the algorithms: the rules and probabilities are the same as in 0.1.0.

### Added
- Documentation site (user guide, example notebooks and API reference) in `doc/`, built with Sphinx and published on GitHub Pages by `.github/workflows/docs.yml`. The project-template pages and the Read the Docs configuration are removed.

- Publication on PyPI from GitHub Actions when a GitHub release is published (`.github/workflows/publish.yml`).
- The tests run on Python 3.10 to 3.13.

### Changed
- Docstrings: the description and the references of `RuleCOSIClassifier` (RuleCOSI, RuleCOSI+, RCProb and RuleLat), the description of every option of `RuleLatConfig`, and the format of the docstrings in `rules.py`. No code changes.
- Python 3.10 or later is required. Python 3.9, which reached its end of life, is no longer supported.
- The dependency on gmpy2 is removed. It was only used to count bits on Python 3.9; `int.bit_count` is used on every supported version.
- Packaging: the README is declared as reStructuredText and its image has an absolute address, only the `rulecosi` package is collected, and the links to the documentation, the source and the changelog are part of the package metadata.
- README and documentation: installation with pip.

## [0.1.0] - 2026-12-29

RCProb, the probabilistic extension of RuleCOSI+. Includes every fix of 0.0.3.

### Added
- `estimation_mode` ('exact', 'hybrid', or a dict of the toggles `merge_filter`, `merge_score`, `pessimistic`, `seq_covering`): exact counting or the Naive Bayes approximation at each search stage. 'exact' is RuleCOSI+. Sequential covering is always exact.
- `rule_proba` ('ensemble', 'empirical', 'mixture'): probability vector of each rule. 'ensemble' is the RuleCOSI+ vector; 'empirical' the class frequencies of the covered training records; 'mixture' the RCProb mixture of the Naive Bayes estimate and an m-estimate whose prior is the ensemble's mean prediction over the covered training records. Default: 'ensemble' in exact mode, 'mixture' otherwise.
- Parameters `nb_alpha`, `tau`, `mix_n0` for the 'mixture' probabilities.
- `predict_proba(X, proba_kind=...)`: all probability kinds are stored on the fitted rules and can be selected without refitting.
- `inference_mode='aggregate'`: sums and normalizes the vectors of all matching rules.
- RuleLat concept-lattice visualization (`build_rulelat`, `render_rulelat`, `save_rulelat`, `RuleCOSIClassifier.to_rulelat`), optional: `pip install rulecosi[rulelat]`.
- `search_stats_`: per-iteration counts of the combination search (pairs, bad- and good-set hits, candidates with an empty intersection, candidates rejected by the approximate merge filter, rejections by coverage, confidence or both, accepted combinations, duplicates), rules after combination, sequential covering and generalization, the metric of each step, the sizes of the good and bad sets, and wall and CPU time of each stage.
- `RuleSet.to_json` / `RuleSet.from_json` (and `to_dict` / `from_dict`): a fitted ruleset is saved with exact thresholds and all probability vectors and reloaded with identical predictions, also in another process.
- Test suite: estimator, invariance and determinism tests, search statistics, serialization, and reproduction tests against RuleCOSI+ (`tests/oracle/build_oracle.py`).
- `examples/RuleCOSI RCProb example.ipynb`: usage example of RCProb next to RuleCOSI+.
- `examples/RuleLat example.ipynb`: usage example of the RuleLat visualization.
- README: usage snippets and citations for RuleCOSI+, RuleLat and RCProb.
- GitHub Actions workflow that runs the test suite on every push (`.github/workflows/tests.yml`); the Travis, AppVeyor and CircleCI configurations are removed.
- `experiments_rcprob/`: protocol, code, datasets and summarized results of the experiments of the RCProb paper.

### Changed
- All rule probability vectors are floored at 1e-12 and renormalized.
- `float_threshold` renamed `eps` (breaking).
- The Naive Bayes evidence of the final rules is summed in a fixed condition order, so the 'mixture' probabilities are bitwise identical across processes.
- Hybrid merging discards candidates whose intersection is empty (the intersection was already computed for sequential covering). Final rules are unchanged; fewer candidates reach sequential covering, and `search_stats_` counts them as zero coverage.
- The 'approx' preset is removed; sequential covering is always exact.

### Performance
None of these changes alters the fitted rules or probabilities; fit time falls by about a third to a half on the benchmark datasets.
- Bit counting with `int.bit_count` (Python >= 3.10; gmpy2 otherwise).
- The exact-threshold sort key is cached on each rule until its antecedent changes.
- Training-set predictions during the search are read from the rules' coverage bitsets instead of evaluating the conditions.
- Sequential covering recomputes only the rules that overlap the records covered in the previous round, and drops rules whose remaining coverage is at or below `cov_threshold`.
- Condition bitsets are built from a column-major copy of the training data.
- The ensemble vector of a merged rule is computed without `np.mean`, and the text of a rule's consequent is cached per class value.

## [0.0.3] - unreleased

RuleCOSI+ bug fixes on top of 0.0.2.

### Fixed
- `_simplify_conditions` never removed redundant conditions (an object-array comparison against a tuple matched nothing), so rules could keep, e.g., both `x > 6.5` and `x > 7.5`.
- Merged antecedents are simplified at merge time (RuleCOSI+ paper, Procedure 1, line 5).
- The bad-combination cache is consulted before a candidate's statistics are computed.
- Multiclass gradient boosting (scikit-learn): a leaf rule stored the raw leaf score at its tree's class position and zeros elsewhere, which is not a probability vector, and leaves with a negative score got the lowest other class index as consequent. The vector and consequent are now the ensemble's mean prediction over the training records in the leaf.
- Rule ordering: ties in the rule string (thresholds rounded to 3 decimals) are broken on exact thresholds, so the order no longer depends on the process.
- `Rule.__init__` failed when `classes=None`.
- `_combine_sliced_rulesets` called `r1.weight()` on an attribute (crash with weighted ensembles).
- scikit-learn >= 1.6: `__sklearn_tags__` (multiclass declared), `n_features_in_`, scikit-learn's feature-count error message; `check_estimator` passes.
- Package version: `_version.py` said 0.0.1 while setup.py said 0.0.2; setup.py now reads `_version.py`. Maintainer e-mail updated.

## [0.0.2] - 2025-01-02

RuleCOSI+ as published (commit cd7acee). Last change: JSON output for rules.

## Unreleased history

- 2025-10-29, 2025-10-30 (cbdcc44, 02304ac): RCProb prototypes.
- 2026-04-17 (04ac975): first implementation of RCProb (Information Sciences submission).
