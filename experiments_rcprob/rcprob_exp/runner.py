"""One job = one manifest row: a group of fits for one dataset, ensemble,
repeat and outer fold. Every fit is a step, saved as soon as it ends; a job
that stops for any reason resumes at the first unsettled step."""
import gzip
import itertools
import json
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import fits
from .calibration import temperature_scaling, venn_abers
from .data import inner_splits, load_dataset, partition
from .isolation import kill_current_child, run_isolated
from .metrics import class_metrics, probability_metrics, ruleset_structure
from .protocol import code_trace, derived_seed
from .limits import (killed_r_process, read_overrides, reopenable,
                     reopenable_steps, step_limits)
from .versions import identity
from .store import JobStore, LockBusy, atomic_write_bytes, atomic_write_json

EXIT_DONE, EXIT_ERROR, EXIT_BUSY, EXIT_REFUSED, EXIT_WAITING, EXIT_INTERRUPTED = 0, 1, 3, 4, 75, 99


class Interrupted(Exception):
    pass


class Waiting(Exception):
    pass


def job_name(row):
    return f"{row['group']}/{row['dataset']}/{row['ens']}/r{row['rep']}f{row['fold']}"


class Job:
    def __init__(self, protocol, phash, row, results_dir):
        self.p, self.phash, self.row = protocol, phash, row
        self.results = Path(results_dir)
        self.name = job_name(row)
        self.store = JobStore(self.results / self.name, identity(protocol, row['group']),
                              protocol['limits']['max_crash_attempts'])
        self.code = code_trace()
        self.overrides = read_overrides(self.results, self.name)
        self.interrupted = False

    # ---- signals ----
    def _on_signal(self, signum, frame):
        self.interrupted = True
        kill_current_child()

    def _install_signals(self):
        for s in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT):
            signal.signal(s, self._on_signal)

    def _check(self):
        if self.interrupted:
            raise Interrupted()

    # ---- steps ----
    def step(self, key, fn, args, time_limit):
        """Run one fit unless it is already settled. Returns (status, value)."""
        self._check()
        base = self.p['limits']
        group = self.row['group']
        tbase = 'ensemble_fit_seconds' if group.startswith('ensemble_') else 'fit_seconds'
        seconds, mem, used = step_limits(base, self.overrides, group, key, time_limit / base[tbase])
        rec = self.store.begin(key)
        if rec is not None and rec['status'] == 'failed' and reopenable(rec, seconds, mem):
            self.store.log('step_reopened', step=key, previous=rec,
                           why=f'limits now {seconds:.0f} s / {mem} GB')
            self.store.state['steps'].pop(key)
            self.store.save()
            rec = self.store.begin(key)
        if rec is not None:
            if rec['status'] == 'done':
                return 'done', self.store.load_result(key)
            return 'failed', None
        time_limit = seconds
        limits = {'seconds': seconds, 'memory_gb': mem}
        if used:
            limits['overrides'] = used
            self.store.log('limits_overridden', step=key, **limits)
        out = run_isolated(fn, args, time_limit, mem * 1024)
        if self.interrupted:
            self.store.interrupt(key)
            raise Interrupted()
        info = {'wall': out.wall, 'cpu': out.cpu, 'peak_rss_mb': out.peak_rss_mb, 'limits': limits,
                'code': self.code,
                'attempts': self.store.step(key).get('attempts', 0)}
        if out.status == 'ok':
            self.store.finish(key, out.value, info)
            return 'done', out.value
        info['error'] = out.error[-2000:]
        self.store.fail(key, out.status, info)
        return 'failed', None

    # ---- entry point ----
    def run(self):
        self._install_signals()
        try:
            self.store.acquire()
        except LockBusy as e:
            print(e, file=sys.stderr)
            return EXIT_BUSY
        try:
            self._check()
            self._reclassify_killed_r()
            if self.store.state.get('done'):
                reopen = reopenable_steps(self.store.state, self.p, self.row['group'], self.overrides)
                if not reopen:
                    return EXIT_DONE
                self.store.log('job_reopened', steps=reopen, why='limits raised since these fits failed')
                self.store.state['done'] = False
                self.store.state.pop('summary', None)
                self.store.save()
            group = self.row['group']
            if group.startswith('ensemble_'):
                self.run_ensemble()
            elif group.startswith('rc_'):
                self.run_rc()
            elif group == 'dt':
                self.run_dt()
            elif group == 'sirus':
                self.run_sirus()
            elif group in ('intrees', 'defrag', 'va_extractor'):
                self.run_extractor()
            else:
                raise ValueError(f'unknown group {group}')
            return EXIT_DONE
        except Interrupted:
            self.store.log('job_interrupted')
            return EXIT_INTERRUPTED
        except Waiting as e:
            self.store.log('job_waiting', reason=str(e))
            return EXIT_WAITING
        finally:
            self.store.release()

    def _reclassify_killed_r(self):
        """Fits recorded as 'error' because the kernel killed their R process
        (job memory limit) are memory failures."""
        changed = False
        for key, rec in self.store.state['steps'].items():
            if killed_r_process(rec):
                rec['reason'] = 'memory'
                rec['reclassified'] = 'error: R process killed by the job memory limit'
                self.store.log('step_reclassified', step=key, reason='memory')
                changed = True
        if changed:
            self.store.save()

    # ---- helpers ----
    def _data(self, part):
        X, y, names = load_dataset(self.row['dataset'])
        train, cal, test = partition(self.p, self.row['dataset'], y,
                                     self.row['rep'], self.row['fold'], part)
        folds = inner_splits(self.p, self.row['dataset'], y, self.row['rep'],
                             self.row['fold'], part, train)
        return X, y, names, train, cal, test, folds

    def _identity(self, *extra):
        r = self.row
        return (r['dataset'], r['ens'], r['rep'], r['fold'], *extra)

    def _write_outputs(self, label, frame, payload):
        out = self.store.dir / 'outputs' / label
        atomic_write_bytes(out / 'predictions.csv.gz',
                           gzip.compress(frame.to_csv(index=False).encode(), mtime=0))
        atomic_write_json(out / 'result.json', payload)

    def _ensemble_store(self, part):
        group = f'ensemble_{part}'
        st = JobStore(self.results / job_name({**self.row, 'group': group}))
        if not st.state.get('done'):
            raise Waiting(f'{group} not finished')
        return st

    # ---- ensemble jobs ----
    def run_ensemble(self):
        part = self.p['groups'][self.row['group']]['partition']
        X, y, _, train, cal, test, folds = self._data(part)
        kind, lim = self.row['ens'], self.p['limits']['ensemble_fit_seconds']
        seed = derived_seed(self.p['base_seed'], 'ensemble', *self._identity(part))
        grid = self.p['ensembles']['grid']
        points = [dict(n_estimators=n, max_depth=d)
                  for n, d in itertools.product(grid['n_estimators'], grid['max_depth'])]
        scores = []
        for g, params in enumerate(points):
            fold_scores = []
            for k, (tr, va) in enumerate(folds):
                st, v = self.step(f'grid/{g:02d}/f{k}', fits.ensemble_grid_point,
                                  (X, y, [(tr, va)], kind, params, seed), lim)
                fold_scores.append(v['mean'] if st == 'done' else None)
            ok = all(s is not None for s in fold_scores)
            scores.append(float(np.mean(fold_scores)) if ok else -np.inf)
        best = int(np.argmax(scores))
        if not np.isfinite(scores[best]):
            self.store.mark_done({'status': 'dnf', 'reason': 'all grid points failed'})
            return
        params = points[best]
        st, _ = self.step('final', fits.ensemble_fit, (X, y, train, kind, params, seed), lim)
        inner_ok = [self.step(f'inner/f{k}', fits.ensemble_fit,
                              (X, y, tr, kind, params, seed), lim)[0] == 'done'
                    for k, (tr, _) in enumerate(folds)]
        status = 'done' if st == 'done' and all(inner_ok) else 'dnf'
        self.store.mark_done({'status': status, 'selected': params, 'scores': scores})

    # ---- rule-extractor jobs ----
    def run_rc(self):
        spec = self.p['groups'][self.row['group']]
        part = spec['partition']
        ens_store = self._ensemble_store(part)
        if ens_store.state['summary']['status'] != 'done':
            self.store.mark_done({'status': 'dnf', 'reason': 'ensemble did not finish'})
            return
        X, y, names, train, cal, test, folds = self._data(part)
        ens = ens_store.load_result('final')
        inner_ens = [ens_store.load_result(f'inner/f{k}') for k in range(len(folds))]
        ens_proba = ens.predict_proba(X[test])
        from .spaces import draw_configs
        configs = draw_configs(self.p, 'rc', *self._identity(part))
        pairs = draw_configs(self.p, 'rc_stage2', *self._identity(part))
        labels = list(range(len(np.unique(y))))
        lim = self.p['limits']['fit_seconds']
        summary = {}
        for arm in spec['arms']:
            mode = self.p['rc_arms'][arm]
            means = []
            for i, cfg in enumerate(configs):
                vals = []
                for k, (tr, va) in enumerate(folds):
                    st, v = self.step(f'hpo/{arm}/{i:02d}/f{k}', fits.rc_config,
                                      (X, y, [(tr, va)], [inner_ens[k]], mode, cfg, names), lim)
                    vals.append(v['mean'] if st == 'done' else None)
                means.append(float(np.mean(vals)) if all(v is not None for v in vals) else -np.inf)
            best = int(np.argmax(means))
            if not np.isfinite(means[best]):
                summary[arm] = {'status': 'dnf', 'reason': 'all configurations failed'}
                continue
            cfg = configs[best]
            losses = []
            for k, (tr, va) in enumerate(folds):
                st, v = self.step(f'stage2/{arm}/f{k}', fits.rc_stage2,
                                  (X, y, [(tr, va)], [inner_ens[k]], mode, cfg, names, pairs, labels),
                                  lim * (1 + len(pairs) // 10))
                losses.append(v['mean'] if st == 'done' else None)
            if any(l is None for l in losses):
                summary[arm] = {'status': 'dnf', 'reason': 'stage 2 failed'}
                continue
            j = int(np.argmin(np.mean(losses, axis=0)))
            st, out = self.step(f'final/{arm}', fits.rc_final,
                                (X, y, train, test, cal, ens, mode, cfg, pairs[j], names,
                                 self.p['proba_kinds']), lim)
            if st != 'done':
                summary[arm] = {'status': 'dnf', 'reason': 'final fit failed'}
                continue
            sel = {'config_index': best, 'config': cfg, 'stage1_scores': means,
                   'pair_index': j, 'pair': pairs[j]}
            summary[arm] = self._rc_outputs(arm, out, sel, y, test, cal, ens_proba, spec, labels)
        self.store.mark_done({'status': 'done', 'arms': summary})

    def _rc_outputs(self, arm, out, sel, y, test, cal, ens_proba, spec, labels):
        from rulecosi.rules import RuleSet
        rs = RuleSet.from_json(out['ruleset_json'])
        ens_pred = ens_proba.argmax(1)
        frame = pd.DataFrame({'row': test, 'y_true': y[test], 'y_pred': out['pred_test'].ravel(),
                              'fired_rule': out['fired_test']})
        for k in range(ens_proba.shape[1]):
            frame[f'ens_p{k}'] = ens_proba[:, k]
        metrics = {}
        for kind, P in out['proba_test'].items():
            for k in range(P.shape[1]):
                frame[f'{kind}_p{k}'] = P[:, k]
            metrics[kind] = probability_metrics(y[test], P)
        metrics['class'] = class_metrics(y[test], out['pred_test'].ravel(), ens_pred)
        metrics['structure'] = ruleset_structure(rs)
        payload = {'arm': arm, 'selection': sel, 'metrics': metrics,
                   'search_stats': out['search_stats'], 'n_combinations': out['n_combinations'],
                   'fit_steps': {k: v for k, v in self.store.state['steps'].items()
                                 if k.startswith(f'final/{arm}')}}
        self._write_outputs(arm, frame, payload)
        atomic_write_bytes(self.store.dir / 'outputs' / arm / 'ruleset.json',
                           out['ruleset_json'].encode())
        result = {'status': 'done', 'metrics': metrics}
        for cal_name in spec.get('calibrators', []):
            kind = 'ensemble' if arm == 'exact' else 'mixture'
            result[cal_name] = self._calibrate(f'{arm}+{cal_name}', cal_name,
                                               out['proba_cal'][kind], y[cal],
                                               out['proba_test'][kind], frame, y, test, ens_pred)
        return result

    def _calibrate(self, label, name, P_cal, y_cal, P_test, base_frame, y, test, ens_pred):
        seed = derived_seed(self.p['base_seed'], 'calibrator', *self._identity(label))
        if name == 'temperature':
            P, extra = temperature_scaling(P_cal, y_cal, P_test, seed)
        else:
            P, extra = venn_abers(P_cal, y_cal, P_test, P_test.shape[1])
        frame = base_frame[['row', 'y_true', 'fired_rule']].copy()
        frame['y_pred'] = P.argmax(1)
        for k in range(P.shape[1]):
            frame[f'p{k}'] = P[:, k]
        if 'p0' in extra:
            p0, p1 = np.asarray(extra['p0']), np.asarray(extra['p1'])
            if p0.ndim == 1:
                frame['va_p0'], frame['va_p1'] = p0, p1
            else:
                for k in range(p0.shape[1]):
                    frame[f'va_p0_{k}'], frame[f'va_p1_{k}'] = p0[:, k], p1[:, k]
        metrics = {'proba': probability_metrics(y[test], P),
                   'class': class_metrics(y[test], P.argmax(1), ens_pred)}
        self._write_outputs(label, frame, {'calibrator': name, 'metrics': metrics,
                                           'temperatures': extra.get('temperatures')})
        return {'status': 'done', 'metrics': metrics}

    # ---- decision tree ----
    def run_dt(self):
        lim = self.p['limits']['fit_seconds']
        from .spaces import draw_configs
        summary = {}
        for part in self.p['groups']['dt']['partitions']:
            ens_store = self._ensemble_store(part)
            X, y, names, train, cal, test, folds = self._data(part)
            seed = derived_seed(self.p['base_seed'], 'dt', *self._identity(part))
            configs = draw_configs(self.p, 'dt', *self._identity(part))
            means = []
            for i, cfg in enumerate(configs):
                vals = [self.step(f'hpo/{part}/{i:02d}/f{k}', fits.dt_config,
                                  (X, y, [(tr, va)], cfg, seed), lim)
                        for k, (tr, va) in enumerate(folds)]
                ok = all(s == 'done' for s, _ in vals)
                means.append(float(np.mean([v['mean'] for _, v in vals])) if ok else -np.inf)
            best = int(np.argmax(means))
            st, out = self.step(f'final/{part}', fits.dt_final,
                                (X, y, train, test, cal, configs[best], seed, names), lim)
            if st != 'done':
                summary[part] = {'status': 'dnf'}
                continue
            ens_pred = (ens_store.load_result('final').predict(X[test])
                        if ens_store.state['summary']['status'] == 'done' else None)
            P = out['proba_test']
            frame = pd.DataFrame({'row': test, 'y_true': y[test], 'y_pred': out['pred_test'],
                                  'fired_leaf': out['fired_test']})
            for k in range(P.shape[1]):
                frame[f'p{k}'] = P[:, k]
            metrics = {'proba': probability_metrics(y[test], P),
                       'class': class_metrics(y[test], out['pred_test'], ens_pred),
                       'structure': out['structure']}
            label = f'dt_{part}'
            self._write_outputs(label, frame, {'selection': {'config_index': best, 'config': configs[best]},
                                               'metrics': metrics})
            atomic_write_json(self.store.dir / 'outputs' / label / 'ruleset.json', out['ruleset'])
            summary[part] = {'status': 'done', 'metrics': metrics}
            if part == 'two_thirds':
                summary['two_thirds+temperature'] = self._calibrate(
                    'dt_two_thirds+temperature', 'temperature', out['proba_cal'], y[cal], P,
                    frame.rename(columns={'fired_leaf': 'fired_rule'}), y, test, ens_pred)
        self.store.mark_done({'status': 'done', 'parts': summary})

    # ---- inTrees, DefragTrees, Venn-Abers extractor ----
    def _search(self, part, space, fn, args_of, seed_key):
        """30-configuration search on the inner folds; returns (configs, means, best)."""
        from .spaces import draw_configs
        configs = draw_configs(self.p, space, *self._identity(part))
        lim = self.p['limits']['fit_seconds']
        means = []
        for i, cfg in enumerate(configs):
            vals = []
            for k in range(len(args_of)):
                st, v = self.step(f'hpo/{part}/{i:02d}/f{k}', fn, args_of[k](cfg), lim)
                vals.append(v['mean'] if st == 'done' else None)
            means.append(float(np.mean(vals)) if all(v is not None for v in vals) else -np.inf)
        best = int(np.argmax(means))
        return configs, means, best

    def run_extractor(self):
        group = self.row['group']
        spec = self.p['groups'][group]
        method = spec['method']
        config_fn, final_fn = getattr(fits, f'{method}_config'), getattr(fits, f'{method}_final')
        lim = self.p['limits']['fit_seconds']
        summary = {}
        for part in spec['partitions']:
            ens_store = self._ensemble_store(part)
            if ens_store.state['summary']['status'] != 'done':
                summary[part] = {'status': 'dnf', 'reason': 'ensemble did not finish'}
                continue
            X, y, names, train, cal, test, folds = self._data(part)
            ens = ens_store.load_result('final')
            inner_ens = [ens_store.load_result(f'inner/f{k}') for k in range(len(folds))]
            seed = derived_seed(self.p['base_seed'], group, *self._identity(part))
            args_of = [(lambda cfg, k=k, tr=tr, va=va: (X, y, [(tr, va)], [inner_ens[k]], cfg, seed))
                       for k, (tr, va) in enumerate(folds)]
            configs, means, best = self._search(part, spec.get('space', method), config_fn, args_of, group)
            label = f'{group}_{part}'
            if not np.isfinite(means[best]):
                summary[part] = {'status': 'dnf', 'reason': 'all configurations failed'}
                continue
            st, out = self.step(f'final/{part}', final_fn,
                                (X, y, train, test, cal, ens, configs[best], seed, names), lim)
            if st != 'done':
                summary[part] = {'status': 'dnf', 'reason': 'final fit failed'}
                continue
            ens_proba = ens.predict_proba(X[test])
            ens_pred = ens_proba.argmax(1)
            frame = pd.DataFrame({'row': test, 'y_true': y[test], 'y_pred': out['pred_test'],
                                  'fired_rule': out['fired_test']})
            for k in range(ens_proba.shape[1]):
                frame[f'ens_p{k}'] = ens_proba[:, k]
            probas = out['proba_test'] if isinstance(out['proba_test'], dict) else {'tree': out['proba_test']}
            metrics = {}
            for kind, P in probas.items():
                for k in range(P.shape[1]):
                    frame[f'{kind}_p{k}'] = P[:, k]
                metrics[kind] = probability_metrics(y[test], P)
                if kind != 'tree':
                    metrics[f'class_argmax_{kind}'] = class_metrics(y[test], P.argmax(1), ens_pred)
            metrics['class'] = class_metrics(y[test], out['pred_test'], ens_pred)
            metrics['structure'] = out['structure']
            primary = spec.get('primary_proba', 'tree')
            self._write_outputs(label, frame, {
                'selection': {'config_index': best, 'config': configs[best], 'stage1_scores': means},
                'primary_proba': primary, 'metrics': metrics,
                'fit_steps': {k: v for k, v in self.store.state['steps'].items() if k == f'final/{part}'}})
            atomic_write_json(self.store.dir / 'outputs' / label / 'ruleset.json', out['ruleset'])
            summary[part] = {'status': 'done', 'metrics': metrics}
            if cal is not None:
                cal_probas = out['proba_cal'] if isinstance(out['proba_cal'], dict) else {'tree': out['proba_cal']}
                for name in spec.get('calibrators', []):      # calibrate the primary probabilities
                    tag = f'{label}+{name}'
                    summary[tag] = self._calibrate(tag, name, cal_probas[primary], y[cal],
                                                   probas[primary], frame, y, test, ens_pred)
        self.store.mark_done({'status': 'done', 'parts': summary})

    # ---- SIRUS: its own forest, one job per fold, binary datasets ----
    def run_sirus(self):
        spec = self.p['groups']['sirus']
        lim = self.p['limits']['fit_seconds']
        part = spec['partitions'][0]
        X, y, names, train, cal, test, folds = self._data(part)
        seed = derived_seed(self.p['base_seed'], 'sirus', *self._identity(part))
        args_of = [(lambda cfg, tr=tr, va=va: (X, y, [(tr, va)], cfg, seed, names)) for tr, va in folds]
        configs, means, best = self._search(part, 'sirus', fits.sirus_config, args_of, 'sirus')
        if not np.isfinite(means[best]):
            self.store.mark_done({'status': 'dnf', 'reason': 'all configurations failed'})
            return
        st, out = self.step(f'final/{part}', fits.sirus_final,
                            (X, y, train, test, cal, configs[best], seed, names), lim)
        if st != 'done':
            self.store.mark_done({'status': 'dnf', 'reason': 'final fit failed'})
            return
        frame = pd.DataFrame({'row': test, 'y_true': y[test], 'y_pred': out['pred_test'],
                              'fired_rule': out['fired_test']})
        P = out['proba_test']
        for k in range(P.shape[1]):
            frame[f'p{k}'] = P[:, k]
        metrics = {'proba': probability_metrics(y[test], P), 'structure': out['structure']}
        for kind in self.p['ensembles']['kinds']:      # fidelity to each shared ensemble
            st_e = self._ensemble_store_for(part, kind)
            if st_e is not None:
                e_pred = st_e.load_result('final').predict(X[test])
                frame[f'ens_{kind}_pred'] = e_pred
                metrics[f'class_vs_{kind}'] = class_metrics(y[test], out['pred_test'], e_pred)
        label = f'sirus_{part}'
        self._write_outputs(label, frame, {
            'selection': {'config_index': best, 'config': configs[best], 'stage1_scores': means},
            'metrics': metrics})
        atomic_write_json(self.store.dir / 'outputs' / label / 'ruleset.json', out['ruleset'])
        self.store.mark_done({'status': 'done', 'metrics': metrics})

    def _ensemble_store_for(self, part, kind):
        group = f'ensemble_{part}'
        st = JobStore(self.results / job_name({**self.row, 'group': group, 'ens': kind}))
        if not st.state.get('done'):
            raise Waiting(f'{group}/{kind} not finished')
        return st if st.state['summary']['status'] == 'done' else None
