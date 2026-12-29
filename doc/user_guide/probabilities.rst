Rule probabilities (RCProb)
===========================

A rule can state more than a class. Every rule carries a class probability
vector, and ``predict_proba`` returns, for each record, the vector of the rule
that answers for it. With these probabilities a rule says, for example, that
the records it covers are benign with a probability of 0.99, which is the
information needed to rank cases or to choose a decision threshold.

This page uses the classifier ``rc`` fitted in :doc:`../quick_start`, which
was fitted with ``estimation_mode='hybrid'``, that is, with RCProb.

RuleCOSI+ and RCProb
--------------------

The two methods are the same class, and ``estimation_mode`` selects one:

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - ``estimation_mode='exact'``
     - ``estimation_mode='hybrid'``
   * - Method
     - RuleCOSI+
     - RCProb
   * - Search for the rules
     - Counts the training records of every candidate rule
     - Estimates the statistics of the candidates with a Naive Bayes
       approximation over the conditions
   * - Probability of a rule (default)
     - ``'ensemble'``
     - ``'mixture'``

The three kinds of probability
------------------------------

Every fitted rule stores three probability vectors, whichever method was
used.

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Kind
     - How it is obtained
   * - ``'ensemble'``
     - The vector of RuleCOSI+. It is the class distribution of the leaf of the
       tree from which the rule comes, averaged when two rules are merged.
   * - ``'empirical'``
     - The class frequencies of all the training records that satisfy the
       conditions of the rule.
   * - ``'mixture'``
     - The probability of RCProb. It combines a Naive Bayes estimate over the
       conditions of the rule with an estimate whose prior is the mean
       prediction of the ensemble for the records of the rule. The more
       records a rule covers, the more weight the first estimate receives.

The kind used by ``predict_proba`` is chosen with the parameter
``rule_proba`` when the classifier is created, and it can also be chosen at
prediction time without fitting again:

.. code-block:: python

   rc.predict_proba(X_test)                          # the kind chosen at fit time
   rc.predict_proba(X_test, proba_kind='ensemble')
   rc.predict_proba(X_test, proba_kind='empirical')
   rc.predict_proba(X_test, proba_kind='mixture')

The choice changes only the stated probabilities. The rules and the predicted
classes are the same for the three kinds.

Looking at the probabilities of each rule
-----------------------------------------

The method ``get_proba`` of a rule returns its vector for a given kind. The
following code plots, for every rule, the probability that it states for its
own class:

.. code-block:: python

   import numpy as np
   import matplotlib.pyplot as plt

   rules = rc.simplified_ruleset_.rules
   labels = [f'r_{i + 1}' for i in range(len(rules))]

   fig, ax = plt.subplots(figsize=(6.5, 3.2))
   for kind, marker in {'ensemble': 'o', 'empirical': 's', 'mixture': '^'}.items():
       p = [np.ravel(r.get_proba(kind))[int(np.ravel(r.y)[0])] for r in rules]
       ax.plot(labels, p, marker, label=kind)
   ax.set_ylabel('Stated probability of the predicted class')
   ax.legend()

.. image:: ../_static/rule_probabilities.png
   :width: 620
   :alt: Stated probability of each rule for the three kinds of probability

In this example, the ensemble-derived vectors state probabilities between
0.61 and 0.78 for rules whose training confidence is above 0.93. The
empirical frequencies are close to their training confidence and reach 1.0
for ``r_4`` and ``r_6``, whose conditions are satisfied only by records of one
class. The mixture states high probabilities that do not reach 1.0. The default rule ``r_10`` states the same value for the three kinds,
which is the class distribution of the records that no rule covers.

Measuring the quality of the probabilities
------------------------------------------

The probabilities are evaluated on data that were not used for fitting, with
the usual measures of scikit-learn. Lower values are better in both.

.. code-block:: python

   from sklearn.metrics import log_loss, brier_score_loss

   for kind in ('ensemble', 'empirical', 'mixture'):
       proba = rc.predict_proba(X_test, proba_kind=kind)
       print(kind, log_loss(y_test, proba), brier_score_loss(y_test, proba[:, 1]))

.. code-block:: text

   ensemble   0.3513  0.0887
   empirical  0.0302  0.0076
   mixture    0.0235  0.0073

These values come from one split of one small dataset and only illustrate the
usage. The paper of RCProb reports the comparison on 26 datasets (see
:doc:`../citing`).

The parameters of the mixture
-----------------------------

Three parameters control the ``'mixture'`` probabilities. Their default
values are a reasonable starting point, and they can be tuned on the log-loss
of a validation set.

.. list-table::
   :header-rows: 1
   :widths: 18 12 70

   * - Parameter
     - Default
     - Effect
   * - ``nb_alpha``
     - 1.0
     - Additive smoothing of the Naive Bayes estimate. Larger values make the
       estimate of each condition less extreme.
   * - ``tau``
     - 0.0
     - Strength of the prior taken from the ensemble. Larger values pull the
       probability of a rule toward the mean prediction of the ensemble for
       its records.
   * - ``mix_n0``
     - 50.0
     - Number of covered records at which the two estimates receive the same
       weight. Rules that cover fewer records rely more on the estimate
       informed by the ensemble.

``tau`` and ``mix_n0`` change only the stated probabilities, so several values
can be compared on the same fitted rules. ``nb_alpha`` is also used during
the search, so changing it can change the rules.
