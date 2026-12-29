"""Random configurations drawn from the protocol's search spaces."""
import numpy as np

from .protocol import derived_seed


def _draw(spec, rng):
    if spec.get('zero_prob') and rng.random() < spec['zero_prob']:
        return 0.0
    if spec.get('none_prob') and rng.random() < spec['none_prob']:
        return None
    d = spec['dist']
    if d == 'uniform':
        return float(rng.uniform(spec['low'], spec['high']))
    if d == 'loguniform':
        return float(np.exp(rng.uniform(np.log(spec['low']), np.log(spec['high']))))
    if d == 'int_uniform':
        return int(rng.integers(spec['low'], spec['high'] + 1))
    if d == 'int_loguniform':
        return int(round(np.exp(rng.uniform(np.log(spec['low']), np.log(spec['high'] + 0.5)) - 0.5)))
    if d == 'choice':
        return spec['values'][int(rng.integers(len(spec['values'])))]
    raise ValueError(f'unknown distribution {d}')


def draw_configs(protocol, space_name, *identity):
    """n_configs configurations; the same identity always gives the same list,
    so every arm of a job sees identical draws."""
    space = protocol['spaces'][space_name]
    rng = np.random.default_rng(derived_seed(protocol['base_seed'], 'space', space_name, *identity))
    return [{k: _draw(v, rng) for k, v in space.items()} for _ in range(protocol['n_configs'])]
