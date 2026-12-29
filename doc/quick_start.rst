Quick start
===========

The following example extracts a ruleset from a gradient boosting ensemble.
It uses the Wisconsin breast cancer file of the ``examples`` folder of the
repository, which has two classes, malignant (0) and benign (1).

.. code-block:: python

   import pandas as pd
   from sklearn.ensemble import GradientBoostingClassifier
   from sklearn.model_selection import train_test_split
   from rulecosi import RuleCOSIClassifier

   data = pd.read_csv('examples/data/wisconsin.csv')
   X, y = data.drop(['Class'], axis=1), data['Class']
   X_train, X_test, y_train, y_test = train_test_split(
       X, y, test_size=0.10, random_state=1212)

   rc = RuleCOSIClassifier(
       base_ensemble=GradientBoostingClassifier(random_state=1212),
       n_estimators=100, tree_max_depth=3,
       conf_threshold=0.9, cov_threshold=0.0,
       estimation_mode='hybrid',          # RCProb; 'exact' is RuleCOSI+
       random_state=1212, column_names=X_train.columns)
   rc.fit(X_train, y_train)

The ensemble can be given already fitted. If it is not fitted, as in this
example, RuleCOSIClassifier fits it first with ``n_estimators`` trees of depth
``tree_max_depth`` and then extracts the rules.

The fitted object is a scikit-learn classifier:

.. code-block:: python

   rc.predict(X_test)          # predicted classes
   rc.predict_proba(X_test)    # class probabilities
   rc.score(X_test, y_test)    # accuracy

The extracted rules are in the attribute ``simplified_ruleset_``:

.. code-block:: python

   rc.simplified_ruleset_.print_rules(heuristics_digits=4, condition_digits=1)

.. code-block:: text

   cov     conf    supp    samples   rule
   0.5863  0.9972  0.5847  [1,359]   r_1: (BlandChromatin ≤ 3.5) ˄ (CellSize ≤ 2.5) ˄ (ClumpThickness ≤ 6.5) ˄ (NormalNucleoli ≤ 3.5) → [1]
   0.2068  0.9685  0.2003  [123,4]   r_2: (CellShape > 3.5) ˄ (ClumpThickness > 5.5) → [0]
   0.0765  0.9787  0.0749  [46,1]    r_3: (CellShape > 3.5) ˄ (CellSize > 4.5) → [0]
   0.0391  1.0000  0.0391  [0,24]    r_4: (BareNuclei ≤ 2.5) ˄ (CellShape ≤ 3.5) ˄ (CellSize ≤ 4.5) ˄ (ClumpThickness ≤ 8.5) ˄ (NormalNucleoli ≤ 8.5) → [1]
   0.0261  0.9375  0.0244  [15,1]    r_5: (BlandChromatin > 4.5) ˄ (CellShape > 2.5) → [0]
   0.0163  1.0000  0.0163  [10,0]    r_6: (ClumpThickness > 9.0) → [0]
   0.0049  1.0000  0.0049  [0,3]     r_7: (BlandChromatin ≤ 3.5) ˄ (CellShape ≤ 2.5) ˄ (CellSize ≤ 4.5) ˄ (NormalNucleoli ≤ 8.5) → [1]
   0.0033  1.0000  0.0033  [2,0]     r_8: (CellSize > 4.5) ˄ (MarginalAdhesion > 1.5) → [0]
   0.0016  1.0000  0.0016  [0,1]     r_9: (BareNuclei ≤ 5.5) ˄ (CellSize ≤ 1.5) ˄ (ClumpThickness ≤ 6.5) ˄ (NormalNucleoli ≤ 8.5) → [1]
   0.0391  0.7083  0.0277  [17,7]    r_10: ( ) → [0]

In this example, the 100 trees of the ensemble contain 791 rules, and the
extracted decision list has 10. :doc:`user_guide/rules` explains how to read
this output, and :doc:`user_guide/probabilities` explains the probabilities
that the rules state.

.. note::

   The outputs of this documentation were obtained with scikit-learn 1.10.
   The trees of the ensemble, and therefore the extracted rules, can differ
   slightly with other versions of the installed libraries.
