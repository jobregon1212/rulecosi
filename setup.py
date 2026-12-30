#! /usr/bin/env python
import codecs
import os

from setuptools import find_packages, setup

# get __version__ from _version.py
ver_file = os.path.join('rulecosi', '_version.py')
with open(ver_file) as f:
    exec(f.read())

DISTNAME = 'rulecosi'
DESCRIPTION = 'A machine learning algorithm to combine and simplify rules ' \
              'from classification tree ensembles. '
with codecs.open('README.md', encoding='utf-8-sig') as f:
    LONG_DESCRIPTION = f.read()
AUTHOR = 'Josue Obregon'
MAINTAINER = 'Josue Obregon'
MAINTAINER_EMAIL = 'jobregon@seoultech.ac.kr'
URL = 'https://eis.seoultech.ac.kr/'
LICENSE = 'MIT'
DOWNLOAD_URL = 'https://github.com/jobregon1212/rulecosi'
PROJECT_URLS = {
    'Documentation': 'https://jobregon1212.github.io/rulecosi/',
    'Source': 'https://github.com/jobregon1212/rulecosi',
    'Changelog': 'https://github.com/jobregon1212/rulecosi/blob/master/CHANGELOG.md',
}
VERSION = __version__
INSTALL_REQUIRES = ['numpy>=1.22.3', 'scipy>=1.8.0', 'scikit-learn>=1.0.2',
                    'pandas>=1.4.1', 'bitarray>=2.5.1']
KEYWORDS = ['rule extraction', 'tree ensembles', 'interpretable machine learning',
            'explainable artificial intelligence', 'decision rules',
            'random forest', 'gradient boosting', 'probability calibration']
CLASSIFIERS = ['Intended Audience :: Science/Research',
               'Intended Audience :: Developers',
               'Programming Language :: Python',
               'Topic :: Software Development',
               'Topic :: Scientific/Engineering',
               'Operating System :: Microsoft :: Windows',
               'Operating System :: POSIX',
               'Operating System :: Unix',
               'Operating System :: MacOS',
               'Programming Language :: Python :: 3',
               'Programming Language :: Python :: 3.10',
               'Programming Language :: Python :: 3.11',
               'Programming Language :: Python :: 3.12',
               'Programming Language :: Python :: 3.13']
EXTRAS_REQUIRE = {
    'tests': [
        'pytest',
        'pytest-cov'],
    'docs': [
        'sphinx',
        'furo',
        'numpydoc',
        'myst-nb'
    ],
    'xgboost': ['xgboost'],
    'lightgbm': ['lightgbm'],
    'catboost': ['catboost'],
    'rulelat': ['graphviz', 'concepts'],
}

setup(name=DISTNAME,
      author=AUTHOR,
      author_email=MAINTAINER_EMAIL,
      maintainer=MAINTAINER,
      maintainer_email=MAINTAINER_EMAIL,
      description=DESCRIPTION,
      license=LICENSE,
      url=URL,
      version=VERSION,
      download_url=DOWNLOAD_URL,
      long_description=LONG_DESCRIPTION,
      long_description_content_type='text/markdown',
      keywords=KEYWORDS,
      project_urls=PROJECT_URLS,
      zip_safe=False,  # the package can run out of an .egg file
      classifiers=CLASSIFIERS,
      packages=find_packages(include=['rulecosi', 'rulecosi.*']),
      python_requires='>=3.10',
      install_requires=INSTALL_REQUIRES,
      extras_require=EXTRAS_REQUIRE)
