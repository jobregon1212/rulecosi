RuleLat: rule lattice visualization
===================================

RuleLat draws a fitted ruleset as a concept lattice. The rules are the objects
and their conditions and classes are the attributes of a formal context, and
the concept lattice of that context is drawn with Graphviz.

RuleLat needs the optional packages graphviz and concepts and the Graphviz
program (see :doc:`../install`).

Drawing a lattice
-----------------

``to_rulelat`` returns a Graphviz graph, which a Jupyter notebook displays
directly, and ``save_rulelat`` writes it to a file:

.. code-block:: python

   rc.to_rulelat(class_of_interest=0)
   rc.save_rulelat('rulelat-example.png', class_of_interest=0)

.. image:: ../_static/rulelat-example.png
   :width: 560
   :alt: RuleLat of the rules of class 0

In the graph, the labels ``r`` are the rules, with their coverage, confidence,
support and the number of training records of each class. The labels ``a`` are
the conditions, and the numbers on the edges are numbers of training records.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Option
     - Effect
   * - ``class_of_interest``
     - Restricts the lattice to the rules that predict one class. Without it,
       the lattice contains all the rules, which is large for long rulesets.
   * - ``config``
     - A ``RuleLatConfig`` object with the rendering options, such as the
       colors, the font sizes, the output format, and
       ``show_condition_ids``, which writes the conditions on the graph in
       place of their labels.

The conditions behind the labels are returned by ``build_rulelat``:

.. code-block:: python

   from rulecosi import build_rulelat

   artifacts = build_rulelat(rc, class_of_interest=0)
   {cond_id: str(cond[1][1])
    for cond_id, cond in artifacts.condition_map.items()
    if cond_id in artifacts.active_condition_ids}

``save_rulelat_many`` writes several formats at once:

.. code-block:: python

   rc.save_rulelat_many('rulelat-example', formats=('pdf', 'svg'),
                        class_of_interest=0)

The complete example is in :doc:`../examples/rulelat_example`.
