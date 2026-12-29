"""The manifest: one row per job, in the order jobs can run (ensemble jobs
first, because the other groups read their ensembles)."""
import json

GROUP_ORDER = ['ensemble_full', 'ensemble_two_thirds', 'rc_raw', 'rc_cal', 'dt',
               'intrees', 'defrag', 'va_extractor', 'sirus']


def _n_classes(name):
    from .data import load_dataset
    return len(set(load_dataset(name)[1]))


def build_rows(protocol, groups=None, datasets=None):
    """One row per group, dataset, ensemble, repeat and fold. Groups with
    binary_only skip multiclass datasets; groups with own_model (SIRUS, which
    fits its own forest) get one row per fold with ens 'own'."""
    rows, n_classes = [], {}
    for group in groups or GROUP_ORDER:
        spec = protocol['groups'][group]
        for ds in datasets or protocol['datasets']:
            if spec.get('binary_only'):
                if ds not in n_classes:
                    n_classes[ds] = _n_classes(ds)
                if n_classes[ds] != 2:
                    continue
            kinds = ['own'] if spec.get('own_model') else protocol['ensembles']['kinds']
            for ens in kinds:
                for rep in range(1, protocol['outer']['repeats'] + 1):
                    for fold in range(1, protocol['outer']['folds'] + 1):
                        rows.append({'index': len(rows), 'group': group, 'dataset': ds,
                                     'ens': ens, 'rep': rep, 'fold': fold})
    return rows


def write_manifest(path, rows):
    with open(path, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')


def read_manifest(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
