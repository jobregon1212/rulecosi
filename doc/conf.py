"""Sphinx configuration of the rulecosi documentation."""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from rulecosi import __version__  # noqa: E402

project = 'rulecosi'
author = 'Josue Obregon'
copyright = '2019-2026, Josue Obregon'
version = release = __version__

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.intersphinx',
    'sphinx.ext.viewcode',
    'numpydoc',
    'myst_nb',
]

# The example notebooks and the RuleLat image live in ../examples. They are
# copied into the documentation tree at build time, under names without spaces.
NOTEBOOKS = {
    'RuleCOSI example.ipynb': 'rulecosi_plus_example.ipynb',
    'RuleCOSI RCProb example.ipynb': 'rcprob_example.ipynb',
    'RuleLat example.ipynb': 'rulelat_example.ipynb',
}
os.makedirs(os.path.join(HERE, 'examples'), exist_ok=True)
for src, dst in NOTEBOOKS.items():
    shutil.copyfile(os.path.join(ROOT, 'examples', src),
                    os.path.join(HERE, 'examples', dst))
shutil.copyfile(os.path.join(ROOT, 'examples', 'rulelat-example.png'),
                os.path.join(HERE, '_static', 'rulelat-example.png'))

# The notebooks are shown with the outputs stored in them.
nb_execution_mode = 'off'

autosummary_generate = True
autodoc_default_options = {'members': True, 'inherited-members': False}
numpydoc_show_class_members = False
numpydoc_class_members_toctree = False

intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'sklearn': ('https://scikit-learn.org/stable', None),
    'numpy': ('https://numpy.org/doc/stable', None),
    'pandas': ('https://pandas.pydata.org/docs', None),
}

exclude_patterns = ['_build', '**.ipynb_checkpoints']
source_suffix = {'.rst': 'restructuredtext', '.md': 'myst-nb',
                 '.ipynb': 'myst-nb'}

html_theme = 'furo'
html_title = f'rulecosi {release}'
html_static_path = ['_static']
