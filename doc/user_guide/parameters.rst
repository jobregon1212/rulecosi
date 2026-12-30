Choosing the parameters
=======================

``RuleCOSIClassifier`` has many parameters, but most uses need only a few of
them. This page groups them by what they control. The complete description of
each one is in :doc:`../api`.

The ensemble
------------

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Parameter
     - Default
     - Effect
   * - ``base_ensemble``
     - None
     - The ensemble from which the rules are extracted, fitted or not. With
       None, a gradient boosting classifier of scikit-learn is used.
   * - ``n_estimators``
     - 5
     - Number of trees, when the ensemble is fitted by the classifier. More
       trees give more candidate rules and a longer extraction.
   * - ``tree_max_depth``
     - 3
     - Depth of the trees, when the ensemble is fitted by the classifier. It
       is the largest number of conditions that a rule taken from one tree
       can have.
   * - ``random_state``
     - None
     - Seed of the ensemble. The extraction itself has no random step.

The method
----------

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Parameter
     - Default
     - Effect
   * - ``estimation_mode``
     - None
     - ``'exact'`` is RuleCOSI+ and ``'hybrid'`` is RCProb. None is the same as
       ``'hybrid'``. A dictionary selects exact or approximate statistics for
       each stage of the search separately.
   * - ``rule_proba``
     - None
     - Probability stated by the rules: ``'ensemble'``, ``'empirical'`` or
       ``'mixture'`` (see :doc:`probabilities`). None uses ``'ensemble'`` with
       the exact mode and ``'mixture'`` otherwise.
   * - ``inference_mode``
     - ``'decision_list'``
     - ``'decision_list'`` predicts with the first matching rule, and
       ``'aggregate'`` combines all the matching rules.

Which rules are kept
--------------------

These are the parameters with the largest effect on the size and the accuracy
of the ruleset, and they are the first ones to tune.

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Parameter
     - Default
     - Effect
   * - ``conf_threshold``
     - 0.5
     - Minimum confidence of a combined rule to be kept. Larger values discard
       more rules and keep only the accurate ones.
   * - ``cov_threshold``
     - 0.0
     - Minimum coverage of a combined rule to be kept. Larger values discard
       the rules that cover few records, which gives smaller rulesets.
   * - ``c``
     - 0.25
     - Confidence level of the pessimistic error used when the conditions of
       a rule are removed (generalization).
   * - ``metric``
     - ``'f1'``
     - Measure that the combination tries to improve: ``'f1'`` (macro
       F-measure) or ``'accuracy'``.

Multiclass problems with CatBoost
---------------------------------

For multiclass problems, the gradient boosting of scikit-learn, XGBoost and
LightGBM build one tree per class in every iteration, whereas CatBoost builds a
single tree that is shared by all the classes. The leaves of a shared tree
mix the classes more, so fewer of its rules reach a confidence of 0.5, the
default ``conf_threshold``, and the rules of some classes can be discarded.

With CatBoost on a multiclass problem, a lower ``conf_threshold`` is
recommended. In a 5-fold cross-validation on five multiclass datasets (30
trees of depth 3, RCProb), the macro-F1 of the rules was 0.55 with the
default threshold and 0.63 with a threshold of 0.3, which is the level
obtained with XGBoost.

The order of the rules
----------------------

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Parameter
     - Default
     - Effect
   * - ``rule_order``
     - ``'supp'``
     - Measure by which the rules are ordered in each iteration: support
       (``'supp'``), coverage (``'cov'``) or confidence (``'conf'``).
   * - ``sort_by_class``
     - None
     - With True, the rules are grouped by class. A list gives the order of
       the classes.

The probabilities of RCProb
---------------------------

``nb_alpha``, ``tau`` and ``mix_n0`` are described in :doc:`probabilities`.

Speed and output
----------------

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Parameter
     - Default
     - Effect
   * - ``early_stop``
     - 0
     - Stops the combination when the metric has not improved during a number
       of iterations equal to this fraction of the number of trees.
   * - ``percent_training``
     - None
     - Fraction of the training data used by the extraction (experimental).
   * - ``column_names``
     - None
     - Names of the attributes, shown in the printed rules.
   * - ``verbose``
     - 0
     - 1 prints the main stages, and 2 prints every iteration.

Tuning with scikit-learn
------------------------

The classifier follows the scikit-learn interface, so its parameters can be
searched with the usual tools:

.. code-block:: python

   from sklearn.model_selection import RandomizedSearchCV
   from scipy.stats import uniform

   search = RandomizedSearchCV(
       RuleCOSIClassifier(base_ensemble=GradientBoostingClassifier(random_state=0),
                          n_estimators=100, estimation_mode='hybrid',
                          random_state=0),
       param_distributions={'conf_threshold': uniform(0.5, 0.45),
                            'cov_threshold': uniform(0.0, 0.05),
                            'c': uniform(0.05, 0.45)},
       n_iter=20, scoring='f1_macro', cv=3, random_state=0)
   search.fit(X_train, y_train)
   search.best_params_

What happened during the search
-------------------------------

After fitting, ``search_stats_`` holds the counts and the times of the
extraction, for example the number of candidate rules that were evaluated in
each iteration and the time of each stage:

.. code-block:: python

   rc.search_stats_['n_rules_final']   # rules of the final ruleset
   rc.search_stats_['stop_reason']     # 'completed', 'early_stop' or 'perfect_metric'
   rc.search_stats_['stages']          # wall and CPU seconds of each stage
   rc.combination_time_                # seconds of the combination
