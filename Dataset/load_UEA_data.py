import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.model_selection import train_test_split
from sktime.datasets import load_from_tsfile_to_dataframe

from Dataset.uea_archive import ensure_dataset

logger = logging.getLogger(__name__)


def load(config):
    data_dir = ensure_dataset(config['data_dir'])
    name = data_dir.name
    cache_path = data_dir / f'{name}.raw.npz'
    train_path = data_dir / f'{name}_TRAIN.ts'
    test_path = data_dir / f'{name}_TEST.ts'

    if cache_path.is_file():
        logger.info('Loading cached UEA series from %s', cache_path)
        with np.load(cache_path) as cache:
            train, labels = cache['train'], cache['train_labels']
            test, test_labels = cache['test'], cache['test_labels']
    elif train_path.is_file() and test_path.is_file():
        train_frame, labels = load_from_tsfile_to_dataframe(str(train_path))
        test_frame, test_labels = load_from_tsfile_to_dataframe(str(test_path))
        max_len = max(len(series) for frame in (train_frame, test_frame) for column in frame for series in frame[column])
        rng = np.random.default_rng(1234)
        train = process_ts_data(train_frame, max_len, rng)
        test = process_ts_data(test_frame, max_len, rng)
        labels, test_labels = labels.astype(str), test_labels.astype(str)
        # Cache the series before splitting or normalization so run settings still apply on a cache hit.
        with TemporaryDirectory(dir=data_dir) as directory:
            temporary_path = Path(directory) / cache_path.name
            np.savez(temporary_path, train=train, train_labels=labels, test=test, test_labels=test_labels)
            temporary_path.replace(cache_path)
    else:
        logger.info('Loading legacy preprocessed dataset %s', name)
        cache = np.load(data_dir / f'{name}.npy', allow_pickle=True).item()
        train, labels = cache['All_train_data'], cache['All_train_label']
        test, test_labels = cache['test_data'], cache['test_label']

    try:
        train_indices, val_indices = train_test_split(
            np.arange(len(labels)), test_size=config['val_ratio'], stratify=labels,
            random_state=config.get('seed', 1234),
        )
    except ValueError as error:
        raise ValueError(f'Cannot split {name} with --val_ratio {config["val_ratio"]}: {error}') from error
    train_data = train[train_indices]
    val_data = train[val_indices]

    if config['Norm']:
        mean = train_data.mean(axis=(0, 2), keepdims=True)
        std = train_data.std(axis=2, keepdims=True).max(axis=0, keepdims=True)
        std[std == 0] = 1
        train_data = (train_data - mean) / std
        val_data = (val_data - mean) / std
        test = (test - mean) / std

    return {
        'train_data': train_data,
        'train_label': labels[train_indices],
        'val_data': val_data,
        'val_label': labels[val_indices],
        'test_data': test,
        'test_label': test_labels,
    }


def process_ts_data(frame, max_len, rng):
    series_data = np.zeros((len(frame), len(frame.columns), max_len), dtype=np.float32)
    for dimension, column in enumerate(frame):
        for row, series in enumerate(frame[column]):
            series_data[row, dimension, :len(series)] = series.to_numpy()
    missing = np.isnan(series_data)
    series_data[missing] = rng.random(np.count_nonzero(missing)) / 1000
    return series_data
