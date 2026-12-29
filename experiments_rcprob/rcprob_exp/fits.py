"""Functions executed in the isolated child process. Each takes the data and
indices, fits, evaluates, and returns plain Python objects."""
import json

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score, log_loss
from sklearn.tree import DecisionTreeClassifier

from rulecosi import RuleCOSIClassifier


def make_ensemble(kind, n_estimators, max_depth, seed):
    cls = RandomForestClassifier if kind == 'RF' else GradientBoostingClassifier
    kw = dict(n_estimators=n_estimators, max_depth=max_depth, random_state=seed)
    if kind == 'RF':
        kw['n_jobs'] = 1
    return cls(**kw)


def ensemble_grid_point(X, y, folds, kind, params, seed):
    scores = []
    for tr, va in folds:
        m = make_ensemble(kind, seed=seed, **params).fit(X[tr], y[tr])
        scores.append(f1_score(y[va], m.predict(X[va]), average='macro'))
    return {'scores': scores, 'mean': float(np.mean(scores))}


def ensemble_fit(X, y, idx, kind, params, seed):
    return make_ensemble(kind, seed=seed, **params).fit(X[idx], y[idx])


def _rc_model(ens, arm_mode, cfg, feature_names, tau=0.0, mix_n0=50.0):
    return RuleCOSIClassifier(
        base_ensemble=ens, estimation_mode=dict(arm_mode), rule_proba='ensemble',
        conf_threshold=cfg['conf_threshold'], cov_threshold=cfg['cov_threshold'],
        c=cfg['c'], nb_alpha=cfg['nb_alpha'], tau=tau, mix_n0=mix_n0,
        column_names=feature_names)


def rc_config(X, y, folds, inner_ens, arm_mode, cfg, feature_names):
    """Stage 1: inner macro-F1 of one configuration (the probability kind does
    not change the predictions under decision-list inference)."""
    scores, n_rules = [], []
    for (tr, va), ens in zip(folds, inner_ens):
        m = _rc_model(ens, arm_mode, cfg, feature_names).fit(X[tr], y[tr])
        scores.append(f1_score(y[va], m.predict(X[va]), average='macro'))
        n_rules.append(len(m.simplified_ruleset_.rules))
    return {'scores': scores, 'mean': float(np.mean(scores)), 'n_rules': n_rules}


def _set_mixture(m, tau, mix_n0):
    m.tau, m.mix_n0 = tau, mix_n0
    m._rule_heuristics.tau, m._rule_heuristics.mix_n0 = float(tau), float(mix_n0)
    m._attach_rule_probabilities()


def rc_stage2(X, y, folds, inner_ens, arm_mode, cfg, feature_names, pairs, labels):
    """Stage 2: inner log-loss of the mixture probabilities for every (tau, n0)
    pair, on the rulesets of the configuration selected in stage 1."""
    losses = np.zeros((len(folds), len(pairs)))
    for i, ((tr, va), ens) in enumerate(zip(folds, inner_ens)):
        m = _rc_model(ens, arm_mode, cfg, feature_names).fit(X[tr], y[tr])
        for j, p in enumerate(pairs):
            _set_mixture(m, p['tau'], p['mix_n0'])
            P = m.predict_proba(X[va], proba_kind='mixture')
            losses[i, j] = log_loss(y[va], np.clip(P, 1e-15, 1), labels=labels)
    return {'losses': losses.tolist(), 'mean': losses.mean(0).tolist()}


def rc_final(X, y, train, test, cal, ens, arm_mode, cfg, pair, feature_names, kinds):
    m = _rc_model(ens, arm_mode, cfg, feature_names, pair['tau'], pair['mix_n0'])
    m.fit(X[train], y[train])
    out = {'pred_test': m.predict(X[test]),
           'proba_test': {k: m.predict_proba(X[test], proba_kind=k) for k in kinds},
           'fired_test': _fired_rule(m.simplified_ruleset_, X[test]),
           'ruleset_json': m.simplified_ruleset_.to_json(),
           'search_stats': m.search_stats_,
           'n_combinations': m.n_combinations_,
           'rule_proba_time': m.rule_proba_time_}
    if cal is not None:
        out['proba_cal'] = {k: m.predict_proba(X[cal], proba_kind=k) for k in kinds}
    return out


def _fired_rule(ruleset, X):
    """Index of the first rule that matches each record (decision list)."""
    fired = np.full(len(X), -1)
    for i, rule in enumerate(ruleset.rules):
        _, mask = rule.predict(X)
        fired[(fired < 0) & mask] = i
    return fired


def dt_config(X, y, folds, cfg, seed):
    scores = []
    for tr, va in folds:
        m = DecisionTreeClassifier(random_state=seed, **cfg).fit(X[tr], y[tr])
        scores.append(f1_score(y[va], m.predict(X[va]), average='macro'))
    return {'scores': scores, 'mean': float(np.mean(scores))}


def dt_final(X, y, train, test, cal, cfg, seed, names=None):
    from .simple_rules import tree_rules
    m = DecisionTreeClassifier(random_state=seed, **cfg).fit(X[train], y[train])
    out = {'pred_test': m.predict(X[test]), 'proba_test': m.predict_proba(X[test]),
           'fired_test': m.apply(X[test]), 'structure': _tree_structure(m),
           'ruleset': tree_rules(m, names)}
    if cal is not None:
        out['proba_cal'] = m.predict_proba(X[cal])
    return out


def _tree_structure(m):
    """The tree read as a ruleset: one rule per leaf, its conditions the
    splits on the path from the root."""
    t = m.tree_
    total, distinct, stack = 0, set(), [(0, ())]
    while stack:
        node, path = stack.pop()
        if t.children_left[node] < 0:
            total += len(path)
            distinct.update(path)
            continue
        f, thr = int(t.feature[node]), float(t.threshold[node])
        stack.append((t.children_left[node], path + ((f, 'le', thr),)))
        stack.append((t.children_right[node], path + ((f, 'gt', thr),)))
    n = int(m.get_n_leaves())
    return {'rules': n, 'total_ant': total, 'distinct_ant': len(distinct),
            'cond_per_rule': total / n, 'uniq': len(distinct) / total if total else 1.0}


# ---- shared helpers for the extractors below ----

def _tree_list_rows(ens):
    """Every tree of a fitted sklearn ensemble in inTrees' treeList columns
    (1-based children and features, 0 at leaves; status -1 leaf, 1 split;
    records with x <= split point go left, as in randomForest and sklearn)."""
    rows = []
    for ti, t in enumerate(np.asarray(ens.estimators_).ravel()):
        tr = t.tree_
        for n in range(tr.node_count):
            leaf = tr.children_left[n] < 0
            rows.append([ti + 1,
                         0 if leaf else tr.children_left[n] + 1,
                         0 if leaf else tr.children_right[n] + 1,
                         0 if leaf else int(tr.feature[n]) + 1,
                         0.0 if leaf else float(tr.threshold[n]),
                         -1 if leaf else 1,
                         int(np.argmax(tr.value[n].ravel())) + 1 if leaf else 0])
    return np.asarray(rows, dtype=float)


def _rscript(script, args, workdir):
    import subprocess
    from pathlib import Path
    path = Path(__file__).resolve().parent / 'r' / script
    res = subprocess.run(['Rscript', '--vanilla', str(path), str(workdir), *map(str, args)],
                         capture_output=True, text=True)
    if res.returncode == -9:      # killed by the kernel: the job's memory limit
        raise MemoryError(f'{script}: R process killed (SIGKILL), memory')
    if res.returncode != 0:
        raise RuntimeError(f'{script} failed ({res.returncode}): {res.stderr[-3000:]}')
    return res


# ---- inTrees ----

def intrees_rules(X, y, ens, cfg, seed, X_eval=None):
    """RuleList from inTrees' learner on the given ensemble."""
    import tempfile
    from pathlib import Path
    from .simple_rules import RuleList, parse_r_condition
    with tempfile.TemporaryDirectory(prefix='intrees_') as tmp:
        tmp = Path(tmp)
        np.savetxt(tmp / 'X.csv', X, delimiter=',', fmt='%.17g')
        np.savetxt(tmp / 'y.csv', y, fmt='%d')
        np.savetxt(tmp / 'trees.csv', _tree_list_rows(ens), delimiter=',', fmt='%.17g',
                   header='tree,left,right,var,point,status,prediction', comments='')
        if X_eval is not None:
            np.savetxt(tmp / 'X_eval.csv', X_eval, delimiter=',', fmt='%.17g')
        _rscript('intrees_bridge.R', [cfg['max_decay'], cfg['type_decay'], cfg['min_freq'],
                                      cfg['max_length'], seed % 2 ** 31], tmp)
        learner = json.loads((tmp / 'learner.json').read_text())
        r_pred = ((tmp / 'pred_eval.txt').read_text().split() if X_eval is not None else None)
    rules = [(parse_r_condition(r['condition']), int(r['pred'])) for r in learner[:-1]]
    rl = RuleList(rules, int(learner[-1]['pred']), int(y.max()) + 1).fit_distributions(X, y)
    rl.learner = learner
    return (rl, r_pred) if X_eval is not None else rl


def _rule_list_config(build, X, y, folds, inner_ens, cfg, seed):
    scores, n_rules = [], []
    for (tr, va), ens in zip(folds, inner_ens):
        rl = build(X[tr], y[tr], ens, cfg, seed)
        scores.append(f1_score(y[va], rl.predict(X[va]), average='macro'))
        n_rules.append(len(rl.rules) + 1)
    return {'scores': scores, 'mean': float(np.mean(scores)), 'n_rules': n_rules}


def _rule_list_final(build, X, y, train, test, cal, ens, cfg, seed, names):
    import time
    t0 = time.process_time()
    rl = build(X[train], y[train], ens, cfg, seed)
    out = {'fit_cpu': time.process_time() - t0,
           'pred_test': rl.predict(X[test]), 'fired_test': rl.fired(X[test]),
           'proba_test': {k: rl.predict_proba(X[test], k) for k in ('covered', 'fired')},
           'structure': rl.structure(), 'ruleset': rl.to_dict(names)}
    if cal is not None:
        out['proba_cal'] = {k: rl.predict_proba(X[cal], k) for k in ('covered', 'fired')}
    return out


def intrees_config(X, y, folds, inner_ens, cfg, seed):
    return _rule_list_config(intrees_rules, X, y, folds, inner_ens, cfg, seed)


def intrees_final(X, y, train, test, cal, ens, cfg, seed, names):
    return _rule_list_final(intrees_rules, X, y, train, test, cal, ens, cfg, seed, names)


# ---- DefragTrees ----

def defrag_rules(X, y, ens, cfg, seed):
    """RuleList from DefragTrees (Hara and Hayashi, 2018), FAB fit, with the
    settings of the submission (qitr 0, one restart). The rules keep the
    class the model predicts; DefragModel.predict is a decision list over
    rule_ with pred_default_ for uncovered records."""
    from .defragTrees import DefragModel
    from .simple_rules import RuleList
    splitter = DefragModel.parseSLtrees(ens)
    m = DefragModel(modeltype='classification', maxitr=cfg['maxitr'], qitr=0, tol=1e-6,
                    restart=1, verbose=0, seed=seed % 2 ** 31)
    m.fit(X, y, splitter, cfg['kmax'], fittype='FAB')
    rules = [([(int(f) - 1, '>' if is_upper else '<=', float(v)) for f, is_upper, v in r], int(p))
             for r, p in zip(m.rule_, m.pred_)]
    rl = RuleList(rules, int(m.pred_default_), int(y.max()) + 1).fit_distributions(X, y)
    rl.model = m
    return rl


def defrag_config(X, y, folds, inner_ens, cfg, seed):
    return _rule_list_config(defrag_rules, X, y, folds, inner_ens, cfg, seed)


def defrag_final(X, y, train, test, cal, ens, cfg, seed, names):
    return _rule_list_final(defrag_rules, X, y, train, test, cal, ens, cfg, seed, names)


# ---- SIRUS (binary) ----

def sirus_proba(X, y, cfg, seed, names, evals):
    """Probability of class 1 from the R package sirus for each matrix in
    evals (dict name -> X); also the model's rules."""
    import tempfile
    from pathlib import Path
    import pandas as pd
    cols = [f'v{i}' for i in range(X.shape[1])]       # safe names; real names kept in to_dict
    with tempfile.TemporaryDirectory(prefix='sirus_') as tmp:
        tmp = Path(tmp)
        df = pd.DataFrame(X, columns=cols)
        df['y'] = y
        df.to_csv(tmp / 'train.csv', index=False, float_format='%.17g')
        for name, Xe in evals.items():
            pd.DataFrame(Xe, columns=cols).to_csv(tmp / f'eval_{name}.csv', index=False,
                                                  float_format='%.17g')
        _rscript('sirus_bridge.R', [cfg['num_rule'], cfg['q'], seed % 2 ** 31], tmp)
        probas = {n: np.loadtxt(tmp / f'proba_{n}.txt', ndmin=1) for n in evals}
        rules = json.loads((tmp / 'rules.json').read_text())
        text = (tmp / 'rules.txt').read_text()
    for i, c in reversed(list(enumerate(cols))):        # readable rules for the case study
        text = text.replace(c, names[i] if names is not None else c)
    rules['text'] = text
    rules['feature_names'] = names
    return probas, rules


def _two_col(p):
    p = np.clip(p, 0.0, 1.0)
    return np.column_stack([1 - p, p])


def sirus_config(X, y, folds, cfg, seed, names):
    scores = []
    for tr, va in folds:
        p, _ = sirus_proba(X[tr], y[tr], cfg, seed, names, {'va': X[va]})
        scores.append(f1_score(y[va], (p['va'] > 0.5).astype(int), average='macro'))
    return {'scores': scores, 'mean': float(np.mean(scores))}


def sirus_final(X, y, train, test, cal, cfg, seed, names):
    evals = {'test': X[test]}
    if cal is not None:
        evals['cal'] = X[cal]
    p, rules = sirus_proba(X[train], y[train], cfg, seed, names, evals)
    out = {'pred_test': (p['test'] > 0.5).astype(int), 'proba_test': _two_col(p['test']),
           'fired_test': np.full(len(test), -1), 'ruleset': rules,
           'structure': _sirus_structure(rules)}
    if cal is not None:
        out['proba_cal'] = _two_col(p['cal'])
    return out


def _sirus_structure(rules):
    """SIRUS rules are averaged, not a decision list; rules counted without a
    default rule."""
    conds = []
    for r in rules['rules']:
        for split in (r if isinstance(r[0], list) else [r]):
            conds.append(tuple(map(str, split)))
    n = len(rules['rules'])
    return {'rules': n, 'total_ant': len(conds), 'distinct_ant': len(set(conds)),
            'cond_per_rule': len(conds) / n if n else 0.0,
            'uniq': len(set(conds)) / len(conds) if conds else 1.0}


# ---- Venn-Abers extractor (Johansson et al., 2022), tree part ----

def _oracle_tree(X, y_oracle, cfg, seed):
    return DecisionTreeClassifier(random_state=seed, **cfg).fit(X, y_oracle)


def va_tree_config(X, y, folds, inner_ens, cfg, seed):
    """A tree fitted to the inner ensemble's predicted labels on the inner
    training part, scored on the true labels of the validation part."""
    scores = []
    for (tr, va), ens in zip(folds, inner_ens):
        m = _oracle_tree(X[tr], ens.predict(X[tr]), cfg, seed)
        scores.append(f1_score(y[va], m.predict(X[va]), average='macro'))
    return {'scores': scores, 'mean': float(np.mean(scores))}


def va_tree_final(X, y, train, test, cal, ens, cfg, seed, names):
    from .simple_rules import tree_rules
    m = _oracle_tree(X[train], ens.predict(X[train]), cfg, seed)
    P_test = np.zeros((len(test), int(y.max()) + 1))
    P_test[:, m.classes_] = m.predict_proba(X[test])
    P_cal = np.zeros((len(cal), P_test.shape[1]))
    P_cal[:, m.classes_] = m.predict_proba(X[cal])
    return {'pred_test': m.predict(X[test]), 'proba_test': P_test, 'proba_cal': P_cal,
            'fired_test': m.apply(X[test]), 'structure': _tree_structure(m),
            'ruleset': tree_rules(m, names)}
