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

Restricting the lattice to one class
------------------------------------

``class_of_interest`` restricts the lattice to the rules that predict one
class. Without it, the lattice contains all the rules, which is large for long
rulesets.

Customizing the graph
---------------------

The appearance of the graph is controlled by a :class:`rulecosi.RuleLatConfig`
object, passed as ``config``. All its options have a default value, so only
the ones to change are given. The API page of the class describes every
option. The most common changes are the following.

Hide the measures of the rules, change the color of the nodes and make the
edges thicker:

.. code-block:: python

   from rulecosi import RuleLatConfig

   config = RuleLatConfig(show_rule_metrics=False, node_fillcolor='#cfe2f3',
                          edge_penwidth_max=10.0)
   rc.save_rulelat('rulelat-config-example.png', class_of_interest=0,
                   config=config)

.. image:: ../_static/rulelat-config-example.png
   :width: 420
   :alt: RuleLat without the measures of the rules and with another node color

Choose the output format, and give the counts of training records per class:

.. code-block:: python

   config = RuleLatConfig(format='svg', print_all_classes=True)

Change the font sizes and the size of the nodes:

.. code-block:: python

   config = RuleLatConfig(rule_label_fontsize=14.0, metrics_fontsize=12.0,
                          max_node_width=1.2, max_node_height=1.2)

Write the conditions on the graph in place of their labels:

.. code-block:: python

   config = RuleLatConfig(show_condition_ids=False, condition_digits=1,
                          condition_label_fontsize=10.0,
                          stack_condition_labels=True)

The full text of the conditions takes more space than the labels, and
Graphviz can draw neighboring texts on top of each other. For this reason the
labels ``a`` are the default, together with the table of conditions described
next.

The conditions behind the labels
--------------------------------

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
