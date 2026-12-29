"""RuleLat: concept-lattice visualization of a fitted RuleCOSI ruleset.

RuleLat is based on formal concept analysis (FCA). The rules are the objects
and their conditions and classes are the attributes of a formal context, and
the concept lattice of that context is drawn with Graphviz. Each concept of
the lattice groups the rules that share a set of conditions, so a condition
used by several rules is drawn once, above the rules that contain it. The
node of a rule is scaled by its coverage, and the width of an edge by the
number of training records that it represents.

Requires the optional packages ``graphviz`` and ``concepts``.

RuleLat is described in:

Obregon, J., & Jung, J.-Y. (2024). Rule-based visualization of faulty
process conditions in the die-casting manufacturing. Journal of Intelligent
Manufacturing, 35(2), 521-537.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import graphviz
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "RuleLat requires the 'graphviz' Python package. "
        "Install it with `pip install graphviz`."
    ) from exc

try:
    from concepts import Context
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "RuleLat requires the 'concepts' package. "
        "Install it with `pip install concepts`."
    ) from exc


@dataclass
class RuleLatConfig:
    """Rendering options of a RuleLat graph.

    All the options have a default value, so only the ones to change are
    given, for example ``RuleLatConfig(format='svg', show_condition_ids=False)``.
    The object is passed as ``config`` to :func:`build_rulelat`,
    :func:`save_rulelat` and the RuleLat methods of the classifier.

    Graphviz does not place edge labels globally, so the label distances and
    angles are set by hand, with adaptive values computed from node size and
    label length (``*_base``, ``*_node_factor``, ``*_label_factor``,
    ``*_max``). The default values of these options rarely need to change.

    Attributes
    ----------
    graph_name : str, default="RuleLat"
        Name of the Graphviz graph.

    engine : str, default="dot"
        Graphviz layout engine. "dot" gives a hierarchical layout and is the
        recommended one.

    format : str, default="png"
        Output format of the saved file ("png", "pdf" or "svg").

    show_rule_metrics : bool, default=True
        Show the coverage, confidence, support and class distribution of
        each rule.

    show_edge_labels : bool, default=True
        Show the number of training records on each edge.

    show_condition_labels : bool, default=True
        Show the labels of the conditions.

    show_rule_labels : bool, default=True
        Show the identifiers of the rules (r_i).

    show_condition_ids : bool, default=True
        With True, the conditions are shown as a_1, a_2, ... With False, they
        are shown with their full text.

    condition_digits : int, default=1
        Number of decimals of the thresholds when the conditions are shown
        with their full text.

    stack_condition_labels : bool, default=False
        Stack several conditions of the same node vertically.

    print_all_classes : bool, default=False
        With True, the counts of training records are given per class. With
        False, the total counts are used.

    node_shape : str, default="circle"
        Graphviz shape of the nodes.

    node_style : str, default="filled"
        Graphviz style of the nodes.

    node_fillcolor : str, default="#d9d9d9"
        Fill color of the nodes.

    class_node_fillcolor : str, default="#404040"
        Fill color of the class nodes.

    class_node_fontcolor : str, default="white"
        Font color of the class nodes.

    class_node_fontsize : str, default="13"
        Font size inside the class nodes.

    class_node_size : float, default=0.45
        Size of the class nodes, which is fixed.

    base_node_width, base_node_height : float, default=0.30
        Size of the smallest node.

    max_node_width, max_node_height : float, default=0.80
        Size of the largest node. The size of the node of a rule grows with
        the coverage of the rule.

    edge_dir : str, default="none"
        Direction of the edges. "none" draws them without arrowheads.

    edge_color : str, default="#00000066"
        Color of the edges (semi-transparent by default).

    edge_penwidth_min, edge_penwidth_max : float, default=1.0 and 7.0
        Smallest and largest thickness of an edge. The thickness grows with
        the number of training records of the edge.

    minlen : str, default="2"
        Minimum length of an edge, which affects the spacing of the layout.

    rule_label_fontsize : float, default=18.0
        Font size of the rule identifiers (r_i).

    condition_label_fontsize : float, default=18.0
        Font size of the condition labels.

    metrics_fontsize : float, default=10.0
        Font size of the block with the coverage, confidence and support.

    edge_fontsize : float, default=8.0
        Font size of the numbers on the edges.

    subscript_fontsize : float, default=10.0
        Font size of the subscripts of a_i and r_i.

    labeldistance : str, default="1.5"
        Distance of the numbers on the edges.

    rule_id_labeldistance : str, default="2.2"
        Distance of the rule identifier from its node (static fallback).

    rule_id_labelangle : str, default="270"
        Direction of the rule identifier (270 places it below the node).

    rule_id_labeldistance_base, rule_id_labeldistance_node_factor, \
    rule_id_labeldistance_label_factor, rule_id_labeldistance_max : float
        Adaptive distance of the rule identifier, computed from the size of
        the node and the length of the label, up to the maximum.

    rule_metrics_labeldistance : str, default="5.5"
        Distance of the block with the coverage, confidence and support.

    condition_labelangle : str, default="50"
        Angle of the label of a single condition.

    condition_multiline_labelangle : str, default="85"
        Angle of the label of stacked conditions.

    condition_labeldistance : str, default="1.3"
        Distance of the condition labels (static fallback).

    condition_labeldistance_base, condition_labeldistance_node_factor, \
    condition_labeldistance_label_factor, condition_labeldistance_max : float
        Adaptive distance of the condition labels, computed from the size of
        the node and the length of the label, up to the maximum.

    condition_single_labeldistance_base : float, default=1.0
        Base distance of the label of a single condition, which is kept
        closer to the node.

    condition_single_on_rule_labeldistance_extra : float, default=1.4
        Extra distance of a single condition attached to a rule node.

    condition_single_on_rule_labelangle : str, default="90"
        Angle of a single condition attached to a rule node (90 places it
        above the node).

    condition_multiline_on_rule_labeldistance_extra : float, default=0.0
        Extra distance of stacked conditions attached to a rule node.

    condition_multiline_on_rule_labelangle : str, default="90"
        Angle of stacked conditions attached to a rule node.

    Examples
    --------
    >>> from rulecosi import RuleLatConfig
    >>> config = RuleLatConfig(format='svg', show_condition_ids=False,
    ...                        condition_digits=2)
    >>> config.format
    'svg'
    """

    graph_name: str = "RuleLat"
    engine: str = "dot"  # Layout engine (dot = hierarchical, recommended)
    format: str = "png"  # Output format (png, pdf, svg)

    show_rule_metrics: bool = True  # Show cov/conf/supp + class distribution
    show_edge_labels: bool = True  # Show edge counts (number of instances)
    show_condition_labels: bool = True  # Show condition labels (a_i or real conditions)
    show_rule_labels: bool = True  # Show rule IDs (r_i)

    node_shape: str = "circle"
    node_style: str = "filled"
    node_fillcolor: str = "#d9d9d9"  # Default node color (intermediate nodes)

    # class nodes
    class_node_fillcolor: str = "#404040"
    class_node_fontcolor: str = "white"
    class_node_fontsize: str = "13"  # Font size inside class nodes
    class_node_size: float = 0.45  # fixed size for class nodes

    edge_dir: str = "none"  # No arrowheads (undirected visual style)
    edge_color: str = "#00000066"  # semi-transparent

    # Edge thickness scaling
    edge_penwidth_min: float = 1.0
    edge_penwidth_max: float = 7.0  # Maximum thickness (scaled by support)

    base_node_width: float = 0.30
    base_node_height: float = 0.30
    max_node_width: float = 0.80  # Maximum node width (based on coverage)
    max_node_height: float = 0.80

    rule_label_fontsize: float = 18.0  # Rule labels (r_i)
    metrics_fontsize: float = 10.0  # cov/conf/supp block
    edge_fontsize: float = 8.0
    subscript_fontsize: float = 10.0  # Subscript size for a_i, r_i

    condition_label_fontsize: float = 18.0  # Condition labels

    labeldistance: str = "1.5"  # Distance for edge count labels
    minlen: str = "2"  # Minimum edge length (affects layout spacing)

    rule_id_labeldistance: str = "2.2"  # Base distance (static fallback)
    rule_id_labelangle: str = "270"  # Default direction (below node)

    # adaptive distance
    rule_id_labeldistance_base: float = 1.8
    rule_id_labeldistance_node_factor: float = 1.2
    rule_id_labeldistance_label_factor: float = 0.18
    rule_id_labeldistance_max: float = 5.0

    rule_metrics_labeldistance: str = "5.5"  # Distance of cov/conf/supp block

    condition_labelangle: str = "50"  # Default angle (single condition)
    condition_multiline_labelangle: str = "85"  # Angle for stacked conditions (vertical)

    condition_labeldistance: str = "1.3"  # Static fallback distance

    # adaptive distance
    condition_labeldistance_base: float = 2.0
    condition_labeldistance_node_factor: float = 0.8
    condition_labeldistance_label_factor: float = 0.45
    condition_labeldistance_max: float = 8.0

    # Special handling for single condition labels
    condition_single_labeldistance_base: float = 1.0  # Keep single labels closer

    # Special handling when condition is attached to a rule node
    condition_single_on_rule_labeldistance_extra: float = 1.4  # Push away from rule node
    condition_single_on_rule_labelangle: str = "90"  # Move upward

    # stacked conditions on a rule node
    condition_multiline_on_rule_labeldistance_extra: float = 0.0
    condition_multiline_on_rule_labelangle: str = "90"

    condition_digits: int = 1  # Decimal precision for real conditions
    stack_condition_labels: bool = False  # Stack multiple conditions vertically

    show_condition_ids: bool = True

    print_all_classes: bool = False


@dataclass
class RuleLatArtifacts:
    dot: "graphviz.Digraph"
    rule_map: Dict[str, Any]
    condition_map: Dict[str, Tuple[int, Any]]
    context: Any
    active_rule_ids: List[str]
    active_condition_ids: List[str]


def _validate_estimator(estimator: Any) -> None:
    required_attrs = ["simplified_ruleset_", "classes_", "y_"]
    missing = [attr for attr in required_attrs if not hasattr(estimator, attr)]
    if missing:
        raise AttributeError(
            "Estimator is missing required fitted attributes for RuleLat: "
            + ", ".join(missing)
        )

    ruleset = estimator.simplified_ruleset_
    if not hasattr(ruleset, "rules"):
        raise AttributeError("simplified_ruleset_ must expose .rules")
    if not hasattr(ruleset, "ordered_by_rule_condition_map"):
        raise AttributeError(
            "simplified_ruleset_ must expose .ordered_by_rule_condition_map()"
        )


def _rule_class_value(rule: Any) -> Any:
    y = getattr(rule, "y", None)
    if hasattr(y, "item"):
        try:
            return y.item()
        except Exception:
            pass
    if isinstance(y, np.ndarray):
        if y.size == 1:
            return y.reshape(-1)[0]
        return tuple(y.tolist())
    if isinstance(y, (list, tuple)) and len(y) == 1:
        return y[0]
    return y


def _condition_key(condition_entry: Any) -> Any:
    if isinstance(condition_entry, tuple):
        return condition_entry[0]
    return condition_entry


def _safe_scalar_sum(x: Any, axis: Optional[int] = None) -> float:
    arr = np.asarray(x)
    if axis is None:
        return float(arr.sum())
    summed = arr.sum(axis=axis)
    if np.ndim(summed) == 0:
        return float(summed)
    return float(np.asarray(summed).sum())


def _format_percent(value: Any) -> str:
    return f"{100.0 * float(value):.1f}%"


def _format_condition_id_label(cond_id: str, config: RuleLatConfig) -> str:
    label = _make_subscript_label(str(cond_id), config.subscript_fontsize)
    return label


def _html_escape_label(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _format_condition_label(cond_id, condition_map, config):
    if config.show_condition_ids:
        return _make_subscript_label(str(cond_id), config.subscript_fontsize)

    cond_item = condition_map[cond_id][1]
    condition = cond_item[1]

    if hasattr(condition, "__str__"):
        try:
            return _html_escape_label(condition.__str__(digits=config.condition_digits))
        except TypeError:
            return _html_escape_label(str(condition))

    return _html_escape_label(str(condition))


def _make_subscript_label(text: str, subscript_fontsize: float = 8.5) -> str:
    if text.startswith("y"):
        return (
            f'{text[0]}<SUP><FONT POINT-SIZE="{subscript_fontsize}">'
            f'{text[1:]}</FONT></SUP>'
        )
    return (
        f'{text[0]}<SUB><FONT POINT-SIZE="{subscript_fontsize}">'
        f'{text[1:]}</FONT></SUB>'
    )


def _make_object_label(items: Sequence[str]) -> str:
    return "<" + ",".join(items) + ">"


def _node_name(concept: Any) -> str:
    return f"c{concept.index:d}"


def _is_infimum(concept: Any) -> bool:
    return type(concept).__name__ == "Infimum"


def _build_base_maps(estimator: Any) -> Tuple[Dict[str, Any], Dict[str, Tuple[int, Any]]]:
    rules = estimator.simplified_ruleset_.rules

    rule_map: Dict[str, Any] = {}
    for i, rule in enumerate(rules[:-1]):
        rule_map[f"r{i + 1}"] = rule
    if rules:
        rule_map["rd"] = rules[-1]

    ordered_conditions = estimator.simplified_ruleset_.ordered_by_rule_condition_map()
    condition_map: Dict[str, Tuple[int, Any]] = {
        f"a{i + 1}": (i, cond_item)
        for i, cond_item in enumerate(ordered_conditions.items())
    }

    unique, counts = np.unique(estimator.y_, return_counts=True)
    for class_value, count in zip(unique, counts):
        condition_map[f"y({class_value})"] = (int(count), (class_value, None))

    return rule_map, condition_map


def _select_active_subproblem(
        estimator: Any,
        rule_map: Dict[str, Any],
        condition_map: Dict[str, Tuple[int, Any]],
        class_of_interest: Optional[Any],
) -> Tuple[List[str], List[str]]:
    all_rule_ids = list(rule_map.keys())

    if class_of_interest is None:
        active_rule_ids = all_rule_ids
    else:
        active_rule_ids = [
            rule_id
            for rule_id in all_rule_ids
            if _rule_class_value(rule_map[rule_id]) == class_of_interest
        ]

    if not active_rule_ids:
        raise ValueError(
            f"No rules found for class_of_interest={class_of_interest!r}."
        )

    active_condition_keys = set()
    for rule_id in active_rule_ids:
        for cond in getattr(rule_map[rule_id], "A", []):
            active_condition_keys.add(_condition_key(cond))

    active_condition_ids = [
        cond_id
        for cond_id, (_, cond_item) in condition_map.items()
        if (not cond_id.startswith("y(") and _condition_key(cond_item[0]) in active_condition_keys)
    ]

    if class_of_interest is None:
        active_condition_ids += [
            f"y({c})"
            for c in estimator.classes_
            if f"y({c})" in condition_map
        ]

    return active_rule_ids, active_condition_ids


def _build_membership_matrix(
        estimator: Any,
        active_rule_ids: Sequence[str],
        active_condition_ids: Sequence[str],
        rule_map: Dict[str, Any],
        condition_map: Dict[str, Tuple[int, Any]],
) -> List[List[bool]]:
    matrix: List[List[bool]] = []

    for rule_id in active_rule_ids:
        rule = rule_map[rule_id]
        rule_conditions = {_condition_key(c) for c in getattr(rule, "A", [])}
        rule_class = _rule_class_value(rule)

        row: List[bool] = []
        for cond_id in active_condition_ids:
            if cond_id.startswith("y("):
                class_value = _parse_class_id(cond_id)
                row.append(rule_class == class_value)
            else:
                cond_payload = condition_map[cond_id][1]
                cond_key = _condition_key(cond_payload[0])
                row.append(cond_key in rule_conditions)
        matrix.append(row)

    return matrix


def _parse_class_id(class_id: str) -> Any:
    inner = class_id[2:-1]  # y(1) -> 1
    try:
        if "." in inner:
            return float(inner)
        return int(inner)
    except ValueError:
        return inner


def _compute_tot_cov_instances(rule_map: Dict[str, Any], active_rule_ids: Sequence[str]) -> np.ndarray:
    return np.array([np.asarray(rule_map[rule_id].n_samples) for rule_id in active_rule_ids], dtype=object)


def _scale_node_size(coverage: float, config: RuleLatConfig) -> Tuple[str, str]:
    cov = float(max(0.0, min(1.0, coverage)))
    width = config.base_node_width + cov * (config.max_node_width - config.base_node_width)
    height = config.base_node_height + cov * (config.max_node_height - config.base_node_height)
    return f"{width:.3f}", f"{height:.3f}"


def _scale_penwidth(edge_count: float, max_count: float, config: RuleLatConfig) -> str:
    if max_count <= 0:
        return f"{config.edge_penwidth_min:.3f}"
    frac = max(0.0, min(1.0, float(edge_count) / float(max_count)))
    value = config.edge_penwidth_min + frac * (config.edge_penwidth_max - config.edge_penwidth_min)
    return f"{value:.3f}"


def _adaptive_labeldistance(
        width: str,
        labels: Sequence[str],
        base: float,
        node_factor: float,
        label_factor: float,
        max_value: float,
        stacked: bool = False,
        single_label_base: Optional[float] = None,
) -> str:
    node_size = float(width)
    n_labels = len(labels)

    if n_labels == 1 and single_label_base is not None:
        value = single_label_base + 0.6 * node_size
        return f"{min(value, max_value):.2f}"

    max_chars = max((len(str(x)) for x in labels), default=0)
    total_chars = sum(len(str(x)) for x in labels)

    if stacked:
        value = (
                base
                + node_factor * node_size
                + label_factor * max(n_labels - 1, 0)
                + 0.025 * max_chars
        )
    else:
        value = (
                base
                + node_factor * node_size
                + label_factor * max(n_labels - 1, 0)
                + 0.04 * total_chars
        )

    return f"{min(value, max_value):.2f}"


def build_rulelat(
        estimator: Any,
        class_of_interest: Optional[Any] = None,
        config: Optional[RuleLatConfig] = None,
) -> RuleLatArtifacts:
    """Build the RuleLat graph of a fitted estimator.

    The rules are the objects and their conditions and classes are the
    attributes of a formal context, and the concept lattice of that context
    is drawn [1]_.

    Parameters
    ----------
    estimator : RuleCOSIClassifier
        A fitted classifier.

    class_of_interest : object, default=None
        Restricts the lattice to the rules predicting that class. With None,
        the lattice contains all the rules.

    config : RuleLatConfig, default=None
        Rendering options. With None, the default options are used.

    Returns
    -------
    RuleLatArtifacts
        The Graphviz graph (``dot``) together with the rule and condition
        maps and the formal context.

    References
    ----------
    .. [1] Obregon, J., & Jung, J.-Y. (2024). Rule-based visualization of
           faulty process conditions in the die-casting manufacturing.
           Journal of Intelligent Manufacturing, 35(2), 521-537.
    """
    _validate_estimator(estimator)
    config = config or RuleLatConfig()

    axis = 0 if config.print_all_classes else None

    rule_map, condition_map = _build_base_maps(estimator)
    active_rule_ids, active_condition_ids = _select_active_subproblem(
        estimator=estimator,
        rule_map=rule_map,
        condition_map=condition_map,
        class_of_interest=class_of_interest,
    )

    bools = _build_membership_matrix(
        estimator=estimator,
        active_rule_ids=active_rule_ids,
        active_condition_ids=active_condition_ids,
        rule_map=rule_map,
        condition_map=condition_map,
    )
    np_bools = np.asarray(bools, dtype=bool)

    context = Context(active_rule_ids, active_condition_ids, bools)
    tot_cov_instances = _compute_tot_cov_instances(rule_map, active_rule_ids)

    max_edge_count = 0.0
    concept_edge_counts: Dict[Tuple[str, str], float] = {}

    for concept in context.lattice._concepts:
        if _is_infimum(concept):
            continue

        src = _node_name(concept)
        for lower in sorted(concept.lower_neighbors, key=lambda c: c.index):
            if _is_infimum(lower):
                continue

            dst = _node_name(lower)
            edge_count = 0.0

            if lower.objects:
                sub_rule = rule_map[lower.objects[0]]
                edge_count = _safe_scalar_sum(sub_rule.n_samples, axis=axis)


            elif lower.properties:
                first_prop = lower.properties[0]
                if not first_prop.startswith("y("):
                    col_idx = active_condition_ids.index(first_prop)
                    selected = tot_cov_instances[np_bools[:, col_idx]]
                    edge_count = _safe_scalar_sum(selected, axis=axis)
                else:
                    total_covered = [
                        _safe_scalar_sum(rule_map[rule_id].n_samples, axis=axis)
                        for rule_id in lower.extent
                    ]
                    edge_count = float(np.sum(total_covered))

            elif lower.intent:
                total_covered = [
                    _safe_scalar_sum(rule_map[rule_id].n_samples, axis=axis)
                    for rule_id in lower.extent
                ]
                edge_count = float(np.sum(total_covered))

            concept_edge_counts[(src, dst)] = edge_count
            max_edge_count = max(max_edge_count, edge_count)

    dot = graphviz.Digraph(
        name=config.graph_name,
        comment="",
        node_attr={
            "shape": config.node_shape,
            "fixedsize": "true",
            "style": config.node_style,
            "fillcolor": config.node_fillcolor,
            "label": "",
        },
        edge_attr={
            "dir": config.edge_dir,
            "labeldistance": config.labeldistance,
            "minlen": config.minlen,
        },
        engine=config.engine,
    )

    for concept in context.lattice._concepts:
        if _is_infimum(concept):
            continue

        name = _node_name(concept)
        node_attrs: Dict[str, str] = {}

        is_class_node = (
                concept.properties
                and any(str(p).startswith("y(") for p in concept.properties)
        )

        is_rule_node = bool(concept.objects)

        if is_class_node:
            width = f"{config.class_node_size:.3f}"
            height = f"{config.class_node_size:.3f}"

        elif is_rule_node:
            obj_rule = rule_map[concept.objects[0]]
            width, height = _scale_node_size(obj_rule.cov, config)

        else:
            width = f"{config.base_node_width:.3f}"
            height = f"{config.base_node_height:.3f}"

        node_attrs["width"] = width
        node_attrs["height"] = height

        if is_rule_node:
            node_attrs["peripheries"] = "2"

        if is_class_node:
            node_attrs["fillcolor"] = "#404040"
            node_attrs["fontcolor"] = "white"
            node_attrs["fontsize"] = "13"

        node_label = ""

        if is_class_node:
            node_label = _make_object_label(
                [_make_subscript_label(str(p), config.subscript_fontsize) for p in concept.properties if
                 str(p).startswith("y(")]
            )

        dot.node(name, label=node_label, _attributes=node_attrs)

        if concept.objects and config.show_rule_labels:
            label_angle = "280" if concept.objects[0] == "rd" else "270"
            label_angle2 = "365" if concept.objects[0] == "rd" else "305"

            rule_label_items = [
                _make_subscript_label(str(x), config.subscript_fontsize)
                for x in concept.objects
            ]
            rule_id_labeldistance = _adaptive_labeldistance(
                width=width,
                labels=list(concept.objects),
                base=config.rule_id_labeldistance_base,
                node_factor=config.rule_id_labeldistance_node_factor,
                label_factor=config.rule_id_labeldistance_label_factor,
                max_value=config.rule_id_labeldistance_max,
            )

            dot.edge(
                name,
                name,
                headlabel=_make_object_label(rule_label_items),
                labelangle=config.rule_id_labelangle if concept.objects[0] != "rd" else label_angle,
                labeldistance=rule_id_labeldistance,
                color="transparent",
                fontsize=str(config.rule_label_fontsize),
            )

            if config.show_rule_metrics:
                obj_rule = rule_map[concept.objects[0]]
                metrics = (
                    f"\\lcov={_format_percent(obj_rule.cov)}"
                    f"\\lconf={_format_percent(obj_rule.conf)}"
                    f"\\lsupp={_format_percent(obj_rule.supp)}"
                    f"\\l[{int(obj_rule.n_samples[0])},{int(obj_rule.n_samples[1])}]"
                )
                dot.edge(
                    name,
                    name,
                    headlabel=metrics,
                    labelangle=label_angle2,
                    color="transparent",
                    fontsize=str(config.metrics_fontsize),
                    labeldistance=config.rule_metrics_labeldistance,
                )

        if concept.properties and config.show_condition_labels:
            non_class_props = [
                x for x in concept.properties
                if not str(x).startswith("y(")
            ]


            if non_class_props:
                condition_labeldistance = _adaptive_labeldistance(
                    width=width,
                    labels=non_class_props,
                    base=config.condition_labeldistance_base,
                    node_factor=config.condition_labeldistance_node_factor,
                    label_factor=config.condition_labeldistance_label_factor,
                    max_value=config.condition_labeldistance_max,
                    stacked=config.stack_condition_labels,
                    single_label_base=config.condition_single_labeldistance_base,
                )



                condition_items = [
                    _format_condition_label(str(x), condition_map, config)
                    for x in non_class_props
                ]

                is_multiline_condition_label = (
                        config.stack_condition_labels and len(condition_items) > 1
                )

                if is_rule_node:
                    if is_multiline_condition_label:
                        condition_labeldistance = (
                            f"{float(condition_labeldistance) + config.condition_multiline_on_rule_labeldistance_extra:.2f}"
                        )
                        condition_labelangle = config.condition_multiline_on_rule_labelangle
                    else:
                        condition_labeldistance = (
                            f"{float(condition_labeldistance) + config.condition_single_on_rule_labeldistance_extra:.2f}"
                        )
                        condition_labelangle = config.condition_single_on_rule_labelangle
                else:
                    condition_labelangle = (
                        config.condition_multiline_labelangle
                        if is_multiline_condition_label
                        else config.condition_labelangle
                    )

                if config.stack_condition_labels and len(condition_items) > 1:
                    condition_label = "<" + "<BR/>".join(condition_items) + ">"
                else:
                    condition_label = _make_object_label(condition_items)

                dot.edge(
                    name,
                    name,
                    taillabel=condition_label,
                    labelangle=condition_labelangle,
                    labeldistance=condition_labeldistance,
                    color="transparent",
                    fontsize=str(config.condition_label_fontsize),
                )

        for lower in sorted(concept.lower_neighbors, key=lambda c: c.index):
            if _is_infimum(lower):
                continue

            lower_name = _node_name(lower)
            edge_count = concept_edge_counts[(name, lower_name)]
            edge_attrs = {
                "fontsize": str(config.edge_fontsize),
                "penwidth": _scale_penwidth(edge_count, max_edge_count, config),
                "color": config.edge_color,
            }
            if config.show_edge_labels and int(round(edge_count)) != 0:
                edge_attrs["label"] = str(int(round(edge_count)))
            dot.edge(name, lower_name, **edge_attrs)

    return RuleLatArtifacts(
        dot=dot,
        rule_map=rule_map,
        condition_map=condition_map,
        context=context,
        active_rule_ids=active_rule_ids,
        active_condition_ids=active_condition_ids,
    )


def render_rulelat(
        estimator: Any,
        class_of_interest: Optional[Any] = None,
        config: Optional[RuleLatConfig] = None,
):
    """Return the Graphviz graph built by :func:`build_rulelat`."""
    return build_rulelat(
        estimator=estimator,
        class_of_interest=class_of_interest,
        config=config,
    ).dot


def save_rulelat(
        estimator: Any,
        filepath: str | Path,
        class_of_interest: Optional[Any] = None,
        config: Optional[RuleLatConfig] = None,
        cleanup: bool = True,
        format: Optional[str] = None,
) -> Path:
    """Render the RuleLat graph to ``filepath`` (format from ``format`` or
    ``config.format``) and return the path of the written file."""
    config = config or RuleLatConfig()
    artifacts = build_rulelat(
        estimator=estimator,
        class_of_interest=class_of_interest,
        config=config,
    )

    filepath = Path(filepath)
    fmt = format if format is not None else config.format

    render_target = filepath.with_suffix("")
    outpath = artifacts.dot.render(
        filename=str(render_target),
        format=fmt,
        cleanup=cleanup,
    )
    return Path(outpath)


def save_condition_map_from_artifacts(artifacts, filepath: str | Path) -> Path:
    """Write the map from condition ids (a_i) to condition text as JSON."""
    filepath = Path(filepath)

    output = {
        cond_id: str(cond_item[1])
        for cond_id, (_, cond_item) in artifacts.condition_map.items()
        if cond_id.startswith("a")
    }

    with filepath.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    return filepath
