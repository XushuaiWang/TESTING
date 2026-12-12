import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

logger = logging.getLogger(__name__)

# The 2018 UEA collection, with Zenodo record IDs from aeon's dataset index.
UEA_RECORDS = {
    'ArticularyWordRecognition': 11204924,
    'AtrialFibrillation': 11206175,
    'BasicMotions': 11206179,
    'CharacterTrajectories': 18723007,
    'Cricket': 11206185,
    'DuckDuckGeese': 11206189,
    'EigenWorms': 11206196,
    'Epilepsy': 11206204,
    'ERing': 11206210,
    'EthanolConcentration': 11206212,
    'FaceDetection': 11206216,
    'FingerMovements': 11206220,
    'HandMovementDirection': 11206224,
    'Handwriting': 11206227,
    'Heartbeat': 11206229,
    'InsectWingbeat': 21871184,
    'JapaneseVowels': 18735628,
    'Libras': 11206239,
    'LSST': 11206243,
    'MotorImagery': 11206246,
    'NATOPS': 11206248,
    'PenDigits': 11206259,
    'PEMS-SF': 11206252,
    'PhonemeSpectra': 11206261,
    'RacketSports': 11206263,
    'SelfRegulationSCP1': 11206265,
    'SelfRegulationSCP2': 11206269,
    'SpokenArabicDigits': 18734026,
    'StandWalkJump': 11206278,
    'UWaveGestureLibrary': 11206282,
}


def _split_files(dataset_dir):
    return tuple(dataset_dir / f'{dataset_dir.name}_{split}.ts' for split in ('TRAIN', 'TEST'))


def _has_local_data(dataset_dir, *, require_ts=False):
    if not require_ts:
        name = dataset_dir.name
        if (dataset_dir / f'{name}.raw.npz').is_file() or (dataset_dir / f'{name}.npy').is_file():
            return True
    return all(path.is_file() for path in _split_files(dataset_dir))


def dataset_names(root):
    root = Path(root)
    names = set(UEA_RECORDS)
    for directory in (root, root / 'Multivariate_ts'):
        if directory.is_dir():
            names.update(path.name for path in directory.iterdir() if _has_local_data(path))
    return sorted(names)


def ensure_dataset(dataset_dir, *, require_ts=False):
    """Return the local directory, downloading only missing splits when needed."""
    dataset_dir = Path(dataset_dir)
    if _has_local_data(dataset_dir, require_ts=require_ts):
        return dataset_dir

    name = dataset_dir.name
    if dataset_dir.parent.name != 'Multivariate_ts':
        legacy_dir = dataset_dir.parent / 'Multivariate_ts' / name
        if _has_local_data(legacy_dir, require_ts=require_ts):
            return legacy_dir
        if legacy_dir.is_dir() and not dataset_dir.exists():
            dataset_dir = legacy_dir

    record_id = UEA_RECORDS.get(name)
    if record_id is None:
        raise FileNotFoundError(
            f'No complete local dataset at {dataset_dir}. {name!r} is not in the UEA download index.'
        )

    dataset_dir.mkdir(parents=True, exist_ok=True)
    for path in _split_files(dataset_dir):
        if path.is_file():
            continue
        url = f'https://zenodo.org/records/{record_id}/files/{path.name}'
        logger.info('Downloading UEA file %s from %s', path.name, url)
        with TemporaryDirectory(dir=dataset_dir, prefix='.download-') as temporary_dir:
            temporary_path = Path(temporary_dir) / path.name
            try:
                with requests.get(url, stream=True, timeout=(15, 120)) as response:
                    response.raise_for_status()
                    with temporary_path.open('wb') as output:
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            output.write(chunk)
            except requests.RequestException as error:
                raise RuntimeError(f'Could not download UEA file {path.name} from {url}: {error}') from error
            if temporary_path.stat().st_size == 0:
                raise RuntimeError(f'Empty download for UEA file {path.name} from {url}')
            if not path.is_file():
                temporary_path.replace(path)

    return dataset_dir
