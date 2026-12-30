Installation
============

rulecosi requires Python 3.9 or later. It is installed with pip::

  pip install rulecosi

This installs the package with its required dependencies (numpy, scipy,
pandas, scikit-learn, bitarray and gmpy2), and it works with the bagging,
random forest and gradient boosting classifiers of scikit-learn.

Optional packages
-----------------

The support for other ensembles and for the RuleLat visualization is installed
by adding the name of the option in square brackets::

  pip install "rulecosi[xgboost]"
  pip install "rulecosi[lightgbm]"
  pip install "rulecosi[catboost]"
  pip install "rulecosi[rulelat]"

Several options can be given together, separated by commas, for example
``pip install "rulecosi[xgboost,rulelat]"``.

RuleLat also needs the Graphviz program, which is installed separately from
https://graphviz.org/download/.

Development version
-------------------

The development version is installed from a copy of the repository::

  git clone https://github.com/jobregon1212/rulecosi.git
  cd rulecosi
  pip install .

Running the tests
-----------------

From a copy of the repository::

  pip install ".[tests,rulelat]"
  python -m pytest rulecosi/tests -q
