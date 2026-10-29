from ._rulecosi import RuleCOSIClassifier
from .rules import Condition, Rule, RuleSet

from ._version import __version__

# RuleLat needs the optional packages graphviz and concepts
# (pip install rulecosi[rulelat]); its names are imported on first access.
_RULELAT_NAMES = ('RuleLatConfig', 'RuleLatArtifacts', 'build_rulelat',
                  'render_rulelat', 'save_rulelat')


def __getattr__(name):
    if name in _RULELAT_NAMES:
        from . import rulelat
        return getattr(rulelat, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ['RuleCOSIClassifier',
           'RuleSet',
           'Condition',
           'Rule',
           '__version__']
