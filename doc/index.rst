rulecosi
========

rulecosi is a Python package that extracts a small set of rules from a
classification tree ensemble. The rules form a decision list that can be read,
used to predict, and compared with the ensemble that it replaces. The package
is compatible with scikit-learn and has three parts.

* RuleCOSI+ combines and simplifies the trees of an ensemble into a single
  decision list.
* RCProb is the probabilistic extension of RuleCOSI+. It attaches a class
  probability vector to every rule, so the rules state how certain a
  prediction is.
* RuleLat draws a ruleset as a concept lattice.

The supported ensembles are the bagging, random forest and gradient boosting
classifiers of scikit-learn, and the classifiers of XGBoost, LightGBM and
CatBoost.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   install
   quick_start

.. toctree::
   :maxdepth: 2
   :caption: User guide

   user_guide/rules
   user_guide/probabilities
   user_guide/parameters
   user_guide/rulelat

.. toctree::
   :maxdepth: 1
   :caption: Examples

   examples/rulecosi_plus_example
   examples/rcprob_example
   examples/rulelat_example

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api
   changelog
   citing
