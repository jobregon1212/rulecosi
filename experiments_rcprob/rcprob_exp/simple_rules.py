"""Rule lists returned by the external extractors (inTrees, DefragTrees) and
trees read as rule lists (DT, Venn-Abers extractor).

A rule list is evaluated as a decision list: the first rule whose conditions
hold fires, and the default rule takes the records no rule covers. Each rule
keeps the class its method predicts, and two training class distributions
are stored with it:

- covered: training records that satisfy the rule's conditions (the
  convention of the submission's wrappers, and the class inTrees predicts);
- fired: training records for which the rule is the first that holds, i.e.
  the records it answers for under decision-list inference.

The default rule's distribution is that of the training records no rule
fires for, under both conventions."""
import re

import numpy as np

_OPS = {'<=': np.less_equal, '<': np.less, '>': np.greater, '>=': np.greater_equal}
_R_COND = re.compile(r'X\[,(\d+)\]\s*(<=|>=|<|>)\s*([-+0-9.eE]+|Inf|-Inf)')


def parse_r_condition(text):
    """inTrees condition string, e.g. 'X[,3]<=0.5 & X[,7]>1.2', as a list of
    (0-based feature, operator, value). 'X[,1]==X[,1]' (default) gives []."""
    conds = []
    for part in text.split('&'):
        part = part.strip()
        if not part or '==' in part:
            continue
        m = _R_COND.fullmatch(part)
        if not m:
            raise ValueError(f'cannot parse inTrees condition {part!r}')
        conds.append((int(m.group(1)) - 1, m.group(2), float(m.group(3))))
    return conds


def covers(conds, X):
    mask = np.ones(len(X), dtype=bool)
    for f, op, v in conds:
        mask &= _OPS[op](X[:, f], v)
    return mask


def _dist(y, mask, n_classes):
    counts = np.bincount(y[mask], minlength=n_classes).astype(float)
    s = counts.sum()
    return (counts / s if s > 0 else np.full(n_classes, 1.0 / n_classes)), counts


class RuleList:
    def __init__(self, rules, default_pred, n_classes):
        """rules: list of (conditions, predicted class)."""
        self.rules = [(list(c), int(p)) for c, p in rules]
        self.default_pred = int(default_pred)
        self.n_classes = n_classes

    def fired(self, X):
        """Index of the rule that fires for each record; len(rules) = default."""
        out = np.full(len(X), len(self.rules))
        free = np.ones(len(X), dtype=bool)
        for i, (conds, _) in enumerate(self.rules):
            m = free & covers(conds, X)
            out[m] = i
            free &= ~m
        return out

    def fit_distributions(self, X, y):
        """Training class distributions of every rule, both conventions."""
        k, fired = self.n_classes, self.fired(X)
        self.dist = {'covered': [], 'fired': []}
        self.counts = {'covered': [], 'fired': []}
        for i, (conds, _) in enumerate(self.rules):
            for kind, mask in (('covered', covers(conds, X)), ('fired', fired == i)):
                d, c = _dist(y, mask, k)
                self.dist[kind].append(d)
                self.counts[kind].append(c)
        d, c = _dist(y, fired == len(self.rules), k)
        for kind in ('covered', 'fired'):
            self.dist[kind].append(d)
            self.counts[kind].append(c)
        return self

    def predict(self, X):
        preds = np.array([p for _, p in self.rules] + [self.default_pred])
        return preds[self.fired(X)]

    def predict_proba(self, X, kind):
        return np.asarray(self.dist[kind])[self.fired(X)]

    def predict_argmax(self, X, kind):
        return self.predict_proba(X, kind).argmax(1)

    def structure(self):
        """Same measures as ruleset_structure for rulecosi; the default rule
        counts as a rule with no conditions."""
        n = len(self.rules) + 1
        all_c = [c for conds, _ in self.rules for c in conds]
        distinct = len(set(all_c))
        return {'rules': n, 'total_ant': len(all_c), 'distinct_ant': distinct,
                'cond_per_rule': len(all_c) / n,
                'uniq': distinct / len(all_c) if all_c else 1.0}

    def to_dict(self, feature_names, labels=None):
        name = lambda f: feature_names[f] if feature_names is not None else f'x{f}'
        rules = []
        for i, (conds, p) in enumerate(self.rules + [([], self.default_pred)]):
            rules.append({
                'position': i, 'default': i == len(self.rules),
                'conditions': [{'feature': name(f), 'index': f, 'op': op, 'value': v}
                               for f, op, v in conds],
                'predicted_class': p,
                'covered_counts': self.counts['covered'][i].tolist(),
                'fired_counts': self.counts['fired'][i].tolist(),
                'covered_proba': self.dist['covered'][i].tolist(),
                'fired_proba': self.dist['fired'][i].tolist()})
        return {'schema': 'rule_list/1', 'inference': 'decision_list', 'rules': rules,
                'labels': labels}


def tree_rules(tree, feature_names=None):
    """Leaves of a fitted sklearn tree as (conditions, leaf class distribution)."""
    t = tree.tree_
    out, stack = [], [(0, [])]
    while stack:
        node, path = stack.pop()
        if t.children_left[node] < 0:
            v = t.value[node].ravel().astype(float)
            out.append({'leaf': int(node), 'conditions': [
                {'feature': feature_names[f] if feature_names is not None else f'x{f}',
                 'index': f, 'op': op, 'value': thr} for f, op, thr in path],
                'proba': (v / v.sum()).tolist()})
            continue
        f, thr = int(t.feature[node]), float(t.threshold[node])
        stack.append((t.children_right[node], path + [(f, '>', thr)]))
        stack.append((t.children_left[node], path + [(f, '<=', thr)]))
    return {'schema': 'tree_leaves/1', 'inference': 'tree', 'leaves': out}
