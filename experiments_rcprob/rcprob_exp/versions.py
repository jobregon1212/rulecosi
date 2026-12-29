"""What a job's results depend on, so that only changes that can alter them
stop an unfinished job.

1. Design: each job hashes only the protocol entries it reads (design_view).
   The dataset list, the limits, other groups and other methods' spaces are
   left out. A change in the entries a job reads stops that job if it is
   unfinished; finished jobs are never stopped, `status` lists them.
2. Code: METHOD_VERSIONS is raised by hand when a code change alters the
   numbers of a method. `python -m rcprob_exp reference --check` says when:
   it reruns a small fixed experiment and compares it with the stored
   reference. Other code changes stop nothing; every fit records the code it
   ran with (repository file hash and rulecosi version) for traceability.

Raising a version: increase the number, add a line to VERSION_HISTORY, run
`reference --save`."""
import hashlib
import json

METHOD_VERSIONS = {
    'data': 1,          # loading, encoding, outer / inner / calibration splits
    'metrics': 1,       # metrics used for selection and stored with results
    'ensemble': 1,      # ensemble fits and grid selection
    'calibration': 1,   # temperature scaling, Venn-Abers
    'rc': 1,            # RC+ / RCProb fits (includes the rulecosi package)
    'dt': 1,            # decision tree baseline
    'intrees': 1,       # inTrees bridge (R package inTrees)
    'defrag': 1,        # DefragTrees (vendored defragTrees.py)
    'va_extractor': 1,  # tree on ensemble predictions (Venn-Abers part is 'calibration')
    'sirus': 1,         # SIRUS bridge (R package sirus)
}

VERSION_HISTORY = [
    # (date, method, new version, reason)
    ('2026-10-29', '*', 1, 'first version'),
]

GROUP_METHODS = {
    'ensemble_full': ('data', 'metrics', 'ensemble'),
    'ensemble_two_thirds': ('data', 'metrics', 'ensemble'),
    'rc_raw': ('data', 'metrics', 'ensemble', 'rc'),
    'rc_cal': ('data', 'metrics', 'ensemble', 'rc', 'calibration'),
    'dt': ('data', 'metrics', 'ensemble', 'dt', 'calibration'),
    'intrees': ('data', 'metrics', 'ensemble', 'intrees', 'calibration'),
    'defrag': ('data', 'metrics', 'ensemble', 'defrag', 'calibration'),
    'va_extractor': ('data', 'metrics', 'ensemble', 'va_extractor', 'calibration'),
    'sirus': ('data', 'metrics', 'ensemble', 'sirus'),
}

# protocol spaces read by each group besides the shared entries
GROUP_SPACES = {
    'ensemble_full': (), 'ensemble_two_thirds': (),
    'rc_raw': ('rc', 'rc_stage2'), 'rc_cal': ('rc', 'rc_stage2'),
    'dt': ('dt',),
    'intrees': ('intrees',), 'defrag': ('defrag',), 'va_extractor': ('dt',), 'sirus': ('sirus',),
}


def _check_group(group):
    if group not in GROUP_METHODS or group not in GROUP_SPACES:
        raise KeyError(f'group {group} has no entry in versions.py; declare what it depends on')


def design_view(protocol, group):
    """The protocol entries whose values can change this group's results."""
    _check_group(group)
    spec = protocol['groups'][group]
    parts = spec.get('partitions') or [spec.get('partition')]
    needs = spec.get('needs') or []
    needs = [needs] if isinstance(needs, str) else needs
    view = {
        'base_seed': protocol['base_seed'],
        'outer_folds': protocol['outer']['folds'],   # repeats only add jobs
        'inner_folds': protocol['inner_folds'],
        'ensemble_grid': protocol['ensembles']['grid'],
        'selection': protocol['selection'],
        'group': spec,
        'needs': {g: protocol['groups'][g] for g in needs},
    }
    if 'two_thirds' in parts or any(protocol['groups'][g].get('partition') == 'two_thirds' for g in needs):
        view['calibration_fraction'] = protocol['calibration_fraction']
    if GROUP_SPACES[group]:
        view['n_configs'] = protocol['n_configs']
        view['spaces'] = {s: protocol['spaces'][s] for s in GROUP_SPACES[group]}
    if 'arms' in spec:
        view['rc_arms'] = {a: protocol['rc_arms'][a] for a in spec['arms']}
        view['proba_kinds'] = protocol['proba_kinds']
    return view


def versions_for(group):
    _check_group(group)
    return {m: METHOD_VERSIONS[m] for m in GROUP_METHODS[group]}


def identity(protocol, group):
    view = design_view(protocol, group)
    canonical = json.dumps(view, sort_keys=True, separators=(',', ':'))
    return {'design_hash': hashlib.sha256(canonical.encode()).hexdigest(),
            'design': view, 'versions': versions_for(group)}


def differences(recorded, current):
    """Human-readable list of what changed between two identities."""
    out = []
    old, new = recorded.get('design', {}), current['design']
    for k in sorted(set(old) | set(new)):
        if old.get(k) != new.get(k):
            out.append(f'protocol entry {k}')
    for m, v in current['versions'].items():
        if recorded.get('versions', {}).get(m) != v:
            out.append(f'{m} version {recorded.get("versions", {}).get(m)} -> {v}')
    if not out and recorded.get('design_hash') != current['design_hash']:
        out.append('design hash')
    return out
