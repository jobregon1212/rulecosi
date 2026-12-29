Reading and using the rules
===========================

This page uses the classifier ``rc`` fitted in :doc:`../quick_start`.

The decision list
-----------------

The extracted ruleset is a decision list, that is, an ordered list of rules.
To classify a record, the rules are evaluated from the first to the last, and
the first rule whose conditions are all satisfied gives the prediction. The
last rule has no conditions. It is the default rule, and it answers for the
records that no other rule covers.

.. code-block:: text

   cov     conf    supp    samples   rule
   0.5863  0.9972  0.5847  [1,359]   r_1: (BlandChromatin ≤ 3.5) ˄ (CellSize ≤ 2.5) ˄ (ClumpThickness ≤ 6.5) ˄ (NormalNucleoli ≤ 3.5) → [1]
   0.2068  0.9685  0.2003  [123,4]   r_2: (CellShape > 3.5) ˄ (ClumpThickness > 5.5) → [0]
   ...
   0.0391  0.7083  0.0277  [17,7]    r_10: ( ) → [0]

Each line is one rule. The part after the name of the rule is read as
"IF the conditions hold THEN the class is the one after the arrow". For
example, ``r_2`` says that a record with a cell shape above 3.5 and a clump
thickness above 5.5 is classified as class 0 (malignant), provided that
``r_1`` did not already answer for it.

The four columns before the rule are computed on the training data. Because
the list is ordered, each rule is measured on the records that the previous
rules did not cover.

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Column
     - Meaning
   * - samples
     - Number of training records of each class that the rule answers for.
       ``r_2`` answers for 123 records of class 0 and 4 of class 1.
   * - cov
     - Coverage. Share of the training records that the rule answers for
       (127 of 614 for ``r_2``).
   * - conf
     - Confidence, also called precision. Share of those records that belong
       to the class of the rule (123 of 127 for ``r_2``).
   * - supp
     - Support. Share of the training records that the rule answers for and
       classifies correctly, which is the product of coverage and confidence.

The counts of all the rules add up to the number of training records, since
every record is answered by exactly one rule.

A rule with a large coverage describes a general pattern of the data, whereas
the rules at the end of the list usually cover a few records each. The default
rule deserves attention. Its confidence is the lowest of the list in most
cases, because it collects the records that the other rules could not
describe.

The rules as a table
--------------------

``print_rules`` can return the rules as a pandas DataFrame, a string or a
dictionary:

.. code-block:: python

   df = rc.simplified_ruleset_.print_rules(return_object='dataframe')
   df.columns
   # ['cov', 'conf', 'supp', 'samples', '#', 'A', 'y']

The column ``A`` contains the conditions (the antecedent) and ``y`` the
predicted class. The parameters ``heuristics_digits`` and ``condition_digits``
set the number of decimals of the measures and of the thresholds.

The rule objects
----------------

The rules are also available as objects, in order:

.. code-block:: python

   rule = rc.simplified_ruleset_.rules[0]
   rule.y            # predicted class: array([1])
   rule.cov          # 0.5863...
   rule.conf         # 0.9972...
   rule.n_samples    # array([  1, 359])
   rule.get_proba()  # class probability vector: array([0.0012, 0.9988])

Comparing with the ensemble
---------------------------

The fitted ensemble is kept in ``base_ensemble_``, and the rules extracted
from each of its trees are kept in ``original_rulesets_``, so the size and the
predictions of the two models can be compared:

.. code-block:: python

   n_ensemble = sum(len(rs.rules) for rs in rc.original_rulesets_)   # 791
   n_rules = len(rc.simplified_ruleset_.rules)                       # 10

   rc.base_ensemble_.score(X_test.values, y_test)
   rc.score(X_test, y_test)

The share of test records on which the rules and the ensemble predict the
same class is called fidelity:

.. code-block:: python

   (rc.predict(X_test) == rc.base_ensemble_.predict(X_test.values)).mean()

Saving and loading a ruleset
----------------------------

A fitted ruleset is saved as JSON with its exact thresholds and probability
vectors, and it is loaded again with identical predictions:

.. code-block:: python

   from rulecosi import RuleSet

   rc.simplified_ruleset_.to_json('rules.json')

   ruleset = RuleSet.from_json('rules.json')
   ruleset.predict(X_test.values)
   ruleset.predict_proba(X_test.values)

Without a path, ``to_json`` returns the JSON text.

Inference with all matching rules
---------------------------------

By default, only the first matching rule gives the prediction
(``inference_mode='decision_list'``). With ``inference_mode='aggregate'``,
the probability vectors of all the rules that match a record are added and
normalized. The measures printed with the rules describe them as a decision
list, which is the default mode.
