"""Post-hoc calibrators fitted on the calibration third."""
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.model_selection import StratifiedKFold

EPS = 1e-12


def _scale(P, T):
    z = np.log(np.clip(P, EPS, 1)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def _fit_temperature(P, y):
    nll = lambda logT: -np.mean(np.log(np.clip(_scale(P, np.exp(logT))[np.arange(len(y)), y], EPS, 1)))
    res = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method='bounded')
    return float(np.exp(res.x))


def temperature_scaling(P_cal, y_cal, P_test, seed):
    """Temperature fitted on the log probabilities, three-fold within the
    calibration set with the three maps averaged (Kull et al., 2019)."""
    skf = StratifiedKFold(3, shuffle=True, random_state=seed)
    temps, outs = [], []
    for tr, _ in skf.split(P_cal, y_cal):
        T = _fit_temperature(P_cal[tr], y_cal[tr])
        temps.append(T)
        outs.append(_scale(P_test, T))
    return np.mean(outs, axis=0), {'temperatures': temps}


def venn_abers(P_cal, y_cal, P_test, n_classes):
    """Inductive Venn-Abers on the model's probabilities. Two classes: the
    package's binary calibrator on P[:, 1]. More classes: one calibrator per
    class against the rest, renormalized."""
    from venn_abers import VennAbers
    if n_classes == 2:
        va = VennAbers()
        va.fit(P_cal, y_cal)
        p_prime, p01 = va.predict_proba(P_test)
        return np.asarray(p_prime, dtype=float), {'p0': p01[:, 0], 'p1': p01[:, 1]}
    cols, p0s, p1s = [], [], []
    for k in range(n_classes):
        pk_cal = np.column_stack([1 - P_cal[:, k], P_cal[:, k]])
        pk_test = np.column_stack([1 - P_test[:, k], P_test[:, k]])
        va = VennAbers()
        va.fit(pk_cal, (y_cal == k).astype(int))
        p_prime, p01 = va.predict_proba(pk_test)
        cols.append(np.asarray(p_prime)[:, 1])
        p0s.append(p01[:, 0])
        p1s.append(p01[:, 1])
    P = np.clip(np.column_stack(cols), EPS, None)
    return P / P.sum(1, keepdims=True), {'p0': np.column_stack(p0s), 'p1': np.column_stack(p1s)}
