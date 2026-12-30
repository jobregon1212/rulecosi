# RuleCOSI - Rule extraction COmbination and SImplification from classification tree ensembles

[![PyPI](https://img.shields.io/pypi/v/rulecosi.svg)](https://pypi.org/project/rulecosi/)
[![Tests](https://github.com/jobregon1212/rulecosi/actions/workflows/tests.yml/badge.svg)](https://github.com/jobregon1212/rulecosi/actions/workflows/tests.yml)
[![Docs](https://github.com/jobregon1212/rulecosi/actions/workflows/docs.yml/badge.svg)](https://jobregon1212.github.io/rulecosi/)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
[![arXiv](https://img.shields.io/badge/arXiv-2604.25304-b31b1b.svg)](https://arxiv.org/abs/2604.25304)

**RuleCOSI** is a machine learning package that combines and simplifies tree ensembles and generates
a single rule-based classifier that is smaller and simpler. The implementation is compatible with
[scikit-learn](https://scikit-learn.org/stable/).

RuleCOSI+ and RuleLat were developed in the Industrial Artificial Intelligence Laboratory
([IAI](http://iai.khu.ac.kr/wiki/wiki.php)) at Kyung Hee University by
[Josue Obregon](https://eis.seoultech.ac.kr/). RCProb is developed in the Explainable Intelligent Systems
Laboratory ([EIS Lab](https://eis.seoultech.ac.kr/)) at Seoul National University of Science and Technology
(SeoulTech).

Documentation: https://jobregon1212.github.io/rulecosi/

## Installation

rulecosi requires Python 3.10 or later and is installed with pip:

```
pip install rulecosi
```

This installs the basic rulecosi package. It works with the following scikit-learn tree ensembles:
BaggingClassifier, RandomForestClassifier and GradientBoostingClassifier.

The support for other ensembles and for the RuleLat visualization is installed by adding the name of the
option in square brackets. For example, for XGBoost support:

```
pip install "rulecosi[xgboost]"
```

The supported optional packages are xgboost, lightgbm, catboost and rulelat. Several options can be given
together, separated by commas, for example `pip install "rulecosi[xgboost,rulelat]"`. RuleLat also needs
the [Graphviz](https://graphviz.org/download/) software.

The required packages are installed automatically:

- numpy>=1.22.3
- scipy>=1.8.0
- scikit-learn>=1.0.2
- pandas>=1.4.1
- bitarray>=2.5.1

The development version is installed from a copy of the repository:

```
git clone https://github.com/jobregon1212/rulecosi.git
cd rulecosi
pip install .
```

## Usage

The package has three parts. **RuleCOSI+** extracts a decision list from a tree ensemble, **RCProb** adds a
class probability vector to every rule, and **RuleLat** draws a ruleset as a concept lattice. The snippets
below use the data of the
[examples](https://github.com/jobregon1212/rulecosi/tree/master/examples) folder of the repository:

```python
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from rulecosi import RuleCOSIClassifier

data = pd.read_csv('examples/data/wisconsin.csv')
X, y = data.drop(['Class'], axis=1), data['Class']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.10, random_state=1212)

params = dict(metric='f1', n_estimators=100, tree_max_depth=3, conf_threshold=0.9,
              cov_threshold=0.0, random_state=1212, column_names=X_train.columns)
```

### RuleCOSI+

`estimation_mode='exact'` is RuleCOSI+ [1]:

```python
rc_plus = RuleCOSIClassifier(base_ensemble=GradientBoostingClassifier(random_state=1212),
                             estimation_mode='exact', **params)
rc_plus.fit(X_train, y_train)
rc_plus.simplified_ruleset_.print_rules(heuristics_digits=4, condition_digits=1)
```

Output (first rules and the default rule):

```
cov     conf    supp    samples     rule
0.5798  1.0000  0.5798  [0,356]     r_1: (BareNuclei ≤ 2.5) ˄ (CellShape ≤ 3.5) ˄ (Mitoses ≤ 2.5) → [1]
0.2443  0.9800  0.2394  [147,3]     r_2: (CellSize > 4.5) → [0]
0.0570  0.9714  0.0554  [34,1]      r_3: (BareNuclei > 3.5) ˄ (ClumpThickness > 6.5) → [0]
...
0.0358  0.6364  0.0228  [14,8]      r_14: ( ) → [0]
```

### RCProb: rule probabilities

`estimation_mode='hybrid'` is RCProb [3], the probabilistic extension of RuleCOSI+. It uses a Naive Bayes
approximation in the combination search and attaches a class probability vector to every rule, so
`predict_proba` returns the probabilities of the rule that covers each record:

```python
rc_prob = RuleCOSIClassifier(base_ensemble=GradientBoostingClassifier(random_state=1212),
                             estimation_mode='hybrid', **params)
rc_prob.fit(X_train, y_train)
rc_prob.simplified_ruleset_.print_rules(heuristics_digits=4, condition_digits=1)
rc_prob.predict_proba(X_test)[:3].round(4)
```

Output (first rules and the default rule, then the probabilities of three test records):

```
cov     conf    supp    samples     rule
0.5863  0.9972  0.5847  [1,359]     r_1: (BlandChromatin ≤ 3.5) ˄ (CellSize ≤ 2.5) ˄ (ClumpThickness ≤ 6.5) ˄ (NormalNucleoli ≤ 3.5) → [1]
0.2068  0.9685  0.2003  [123,4]     r_2: (CellShape > 3.5) ˄ (ClumpThickness > 5.5) → [0]
0.0765  0.9787  0.0749  [46,1]      r_3: (CellShape > 3.5) ˄ (CellSize > 4.5) → [0]
...
0.0342  0.6190  0.0212  [13,8]      r_10: ( ) → [0]

array([[0.0013, 0.9987],
       [0.0012, 0.9988],
       [0.9935, 0.0065]])
```

Every rule stores three probability vectors, which can be selected at prediction time without refitting:
`'ensemble'` (the RuleCOSI+ vector), `'empirical'` (the class frequencies of the covered training records)
and `'mixture'` (the RCProb probability, the default in hybrid mode):

```python
rc_prob.predict_proba(X_test, proba_kind='ensemble')[:3].round(4)
```

```
array([[0.2929, 0.7071],
       [0.3009, 0.6991],
       [0.7537, 0.2463]])
```

The parameters `nb_alpha`, `tau` and `mix_n0` control the rule probabilities. The complete example is the
notebook
[RuleCOSI RCProb example](https://github.com/jobregon1212/rulecosi/blob/master/examples/RuleCOSI%20RCProb%20example.ipynb),
and the protocol, code, datasets and results of the experiments of the RCProb paper are in the folder
[experiments_rcprob](https://github.com/jobregon1212/rulecosi/tree/master/experiments_rcprob).

### RuleLat: rule lattice visualization

RuleLat [2] draws a fitted ruleset as a concept lattice, in which the rules are the objects and their
conditions and classes are the attributes. It needs the optional packages graphviz and concepts
(`pip install "rulecosi[rulelat]"`) and the [Graphviz](https://graphviz.org/download/) software:

```python
rc_plus.to_rulelat(class_of_interest=0)                       # a Graphviz graph, shown in a notebook
rc_plus.save_rulelat('rulelat-example.png', class_of_interest=0)
```

Output, the lattice of the rules of class 0 (`r` labels are rules, `a` labels are conditions):

<img src="https://raw.githubusercontent.com/jobregon1212/rulecosi/master/examples/rulelat-example.png" width="600" alt="RuleLat of the rules of class 0">

`class_of_interest` restricts the lattice to the rules of one class, and `RuleLatConfig` holds the rendering
options. The complete example is the notebook
[RuleLat example](https://github.com/jobregon1212/rulecosi/blob/master/examples/RuleLat%20example.ipynb).

### Supported ensembles

The algorithm works with different types of tree ensembles:

1. BaggingClassifier (scikit-learn)
2. RandomForestClassifier (scikit-learn)
3. GradientBoostingClassifier (scikit-learn)
4. XGBClassifier (XGBoost)
5. LGBMClassifier (LightGBM)
6. CatBoostClassifier (CatBoost)

All of them are supported for binary and multiclass problems. For multiclass problems with CatBoost, a
lower `conf_threshold` (for example 0.3) is recommended, as explained in the
[documentation](https://jobregon1212.github.io/rulecosi/user_guide/parameters.html).

## Documentation

The documentation is available at https://jobregon1212.github.io/rulecosi/. It contains a user guide
(how to read the rules, the rule probabilities of RCProb, the parameters, and RuleLat), the example
notebooks, and the API reference. The changes of each version are listed in the
[changelog](https://github.com/jobregon1212/rulecosi/blob/master/CHANGELOG.md).

## Development

The development of rulecosi tried to be in line with the one of the scikit-learn community. Therefore, you
can refer to their [Development Guide](https://scikit-learn.org/stable/developers).

## Citing

If you use rulecosi in a scientific publication, we would appreciate a citation to the paper of the part
that you use.

If you use **RuleCOSI+**, please cite:

```bibtex
@article{obregon2023rulecosiplus,
  title = {RuleCOSI+: Rule extraction for interpreting classification tree ensembles},
  journal = {Information Fusion},
  volume = {89},
  pages = {355-381},
  year = {2023},
  issn = {1566-2535},
  doi = {https://doi.org/10.1016/j.inffus.2022.08.021},
  url = {https://www.sciencedirect.com/science/article/pii/S1566253522001129},
  author = {Josue Obregon and Jae-Yoon Jung}
}
```

If you use **RuleLat**, please cite:

```bibtex
@article{obregon2024rulelat,
  title = {Rule-based visualization of faulty process conditions in the die-casting manufacturing},
  journal = {Journal of Intelligent Manufacturing},
  volume = {35},
  number = {2},
  pages = {521-537},
  year = {2024},
  doi = {https://doi.org/10.1007/s10845-022-02057-1},
  author = {Josue Obregon and Jae-Yoon Jung}
}
```

If you use **RCProb**, please cite:

```bibtex
@article{obregon2026rcprob,
  title = {RCProb: Probabilistic rule extraction from classification tree ensembles},
  journal = {arXiv preprint arXiv:2604.25304},
  year = {2026},
  url = {https://arxiv.org/abs/2604.25304},
  author = {Josue Obregon}
}
```

## References

[1] Obregon, J., & Jung, J. Y. (2023). RuleCOSI+: Rule extraction for interpreting classification tree
ensembles. Information Fusion, 89, 355-381.

[2] Obregon, J., & Jung, J. Y. (2024). Rule-based visualization of faulty process conditions in the
die-casting manufacturing. Journal of Intelligent Manufacturing, 35(2), 521-537.

[3] Obregon, J. (2026). RCProb: Probabilistic rule extraction from classification tree ensembles. arXiv
preprint arXiv:2604.25304.
