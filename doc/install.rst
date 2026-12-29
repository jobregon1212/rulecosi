Installation
============

rulecosi requires Python 3.9 or later. It is installed from the source
available on GitHub::

  git clone https://github.com/jobregon1212/rulecosi.git
  cd rulecosi
  pip install .

This installs the package with its required dependencies (numpy, scipy,
pandas, scikit-learn, bitarray and gmpy2), and it works with the bagging,
random forest and gradient boosting classifiers of scikit-learn.

Optional packages
-----------------

The support for other ensembles and for the RuleLat visualization is installed
by adding the name of the option in square brackets::

  pip install .[xgboost]
  pip install .[lightgbm]
  pip install .[catboost]
  pip install .[rulelat]

Several options can be given together, separated by commas, for example
``pip install .[xgboost,rulelat]``.

RuleLat also needs the Graphviz program, which is installed separately from
https://graphviz.org/download/.

Running the tests
-----------------

::

  pip install .[tests,rulelat]
  python -m pytest rulecosi/tests -q
