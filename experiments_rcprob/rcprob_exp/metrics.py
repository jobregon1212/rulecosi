"""Evaluation measures, as defined in Section 5.4 of the submission."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

CLIP = 1e-15


def _binned_gap(p, hit, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        sel = idx == b
        if sel.any():
            total += sel.mean() * abs(hit[sel].mean() - p[sel].mean())
    return total


def probability_metrics(y, P):
    K = P.shape[1]
    Y = np.eye(K)[y]
    return {
        'log_loss': float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], CLIP, 1)))),
        'brier': float(((P - Y) ** 2).sum(1).mean()),
        'conf_ece': float(_binned_gap(P.max(1), (P.argmax(1) == y).astype(float))),
        'cw_ece': float(np.mean([_binned_gap(P[:, k], Y[:, k]) for k in range(K)])),
    }


def class_metrics(y, y_pred, ens_pred=None):
    out = {'macro_f1': float(f1_score(y, y_pred, average='macro')),
           'accuracy': float(accuracy_score(y, y_pred))}
    if ens_pred is not None:
        out['fidelity'] = float(np.mean(y_pred == ens_pred))
    return out


def ruleset_structure(ruleset):
    """Rules (default included), total and distinct conditions, conditions per
    rule and uniq, as in RuleCOSI+."""
    rules = ruleset.rules
    conds = [c for r in rules for _, c in r.A]
    keys = {(c.att_index, c.op.__name__, c.value) for c in conds}
    return {'rules': len(rules), 'total_ant': len(conds), 'distinct_ant': len(keys),
            'cond_per_rule': len(conds) / max(len(rules), 1),
            'uniq': len(keys) / len(conds) if conds else 1.0}
