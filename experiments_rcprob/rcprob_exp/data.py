"""Datasets and splits. Every split is a pure function of the job identity."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from .protocol import derived_seed


def data_dir():
    return Path(os.environ.get('RCPROB_DATA', 'data'))


def load_dataset(name):
    """Features, labels encoded 0..K-1 (sorted as strings, as in
    prepare_datasets.py) and feature names. The class is the last column."""
    df = pd.read_csv(data_dir() / f'{name}.csv')
    raw = df.iloc[:, -1]
    labels = sorted(raw.unique(), key=lambda v: str(v))
    y = raw.map({v: i for i, v in enumerate(labels)}).to_numpy(dtype=int)
    return df.iloc[:, :-1].to_numpy(dtype=float), y, list(df.columns[:-1])


def outer_split(protocol, name, y, rep, fold):
    """Training and test indices of outer fold `fold` (1-based) of repeat `rep`."""
    skf = StratifiedKFold(protocol['outer']['folds'], shuffle=True,
                          random_state=derived_seed(protocol['base_seed'], 'outer', name, rep))
    train, test = list(skf.split(np.zeros(len(y)), y))[fold - 1]
    return train, test


def partition(protocol, name, y, rep, fold, part):
    """Indices the method is trained on ('full' or 'two_thirds'), the
    calibration third (None for 'full') and the test fold."""
    train, test = outer_split(protocol, name, y, rep, fold)
    if part == 'full':
        return train, None, test
    proper, cal = train_test_split(
        train, test_size=protocol['calibration_fraction'], stratify=y[train],
        random_state=derived_seed(protocol['base_seed'], 'calibration', name, rep, fold))
    return np.sort(proper), np.sort(cal), test


def inner_splits(protocol, name, y, rep, fold, part, train):
    """Inner folds as (training, validation) index pairs into the full data."""
    skf = StratifiedKFold(protocol['inner_folds'], shuffle=True,
                          random_state=derived_seed(protocol['base_seed'], 'inner', name, rep, fold, part))
    return [(train[a], train[b]) for a, b in skf.split(np.zeros(len(train)), y[train])]
