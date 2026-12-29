"""Protocol loading and hashing, and seeds derived from job identities."""
import hashlib
import json
from pathlib import Path

import yaml

DEFAULT_PROTOCOL = Path(__file__).resolve().parent.parent / 'protocol' / 'protocol.yaml'


# Execution settings, left out of the hash printed for the whole protocol.
NOT_HASHED = ('limits',)


def load_protocol(path=None):
    """Return (protocol dict, sha256 of its canonical JSON form without the
    execution settings)."""
    with open(path or DEFAULT_PROTOCOL) as f:
        protocol = yaml.safe_load(f)
    design = {k: v for k, v in protocol.items() if k not in NOT_HASHED}
    canonical = json.dumps(design, sort_keys=True, separators=(',', ':'))
    return protocol, hashlib.sha256(canonical.encode()).hexdigest()


def _r_versions():
    """Versions of R and the R packages used (empty when R is absent)."""
    import shutil
    import subprocess
    if shutil.which('Rscript') is None:
        return ''
    res = subprocess.run(['Rscript', '-e', 'cat(R.version.string, sapply(c("inTrees","sirus","RRF"), '
                          'function(p) tryCatch(as.character(packageVersion(p)), error=function(e) "-")))'],
                         capture_output=True, text=True)
    return res.stdout.strip()


_TRACE = None


def code_trace():
    """Recorded with every fit (computed once per process), never checked: sha256 (first 12 characters)
    of this repository's modules and of the rulecosi sources, and rulecosi's
    version."""
    global _TRACE
    if _TRACE is not None:
        return _TRACE
    import rulecosi

    def tree_hash(files):
        h = hashlib.sha256()
        for f in files:
            h.update(f.name.encode())
            h.update(f.read_bytes().replace(b'\r\n', b'\n'))
        return h.hexdigest()[:12]
    here = Path(__file__).resolve().parent
    pkg = Path(rulecosi.__file__).resolve().parent
    import platform
    import numpy
    import sklearn
    _TRACE = {'python': platform.python_version(), 'numpy': numpy.__version__,
            'sklearn': sklearn.__version__, 'r': _r_versions(),
            'repo': tree_hash(sorted(here.glob('*.py')) + sorted(here.glob('r/*.R'))),
            'rulecosi_src': tree_hash(sorted(f for f in pkg.rglob('*.py') if 'tests' not in f.parts)),
            'rulecosi': str(getattr(rulecosi, '__version__', ''))}
    return _TRACE


def derived_seed(base_seed, *parts):
    """Seed for a named purpose, independent of execution order."""
    key = '|'.join([str(base_seed), *map(str, parts)])
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], 'big')
