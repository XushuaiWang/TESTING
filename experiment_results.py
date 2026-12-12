import csv
import json
import logging
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

logger = logging.getLogger(__name__)

METRICS = ('loss', 'accuracy', 'precision', 'recall', 'f1')
SUMMARY_COLUMNS = (
    'dataset', 'best_epoch', 'selection_metric', 'best_val_score',
    *(f'test_{name}' for name in METRICS),
    *(f'val_{name}' for name in METRICS),
    'train_samples', 'val_samples', 'test_samples', 'parameter_count',
    'train_seconds', 'test_seconds', 'elapsed_seconds',
)
CONFIG_COLUMNS = (
    'actual_device', 'seed', 'Net_Type', 'epochs', 'batch_size', 'lr', 'val_ratio', 'Norm',
    'emb_size', 'dim_ff', 'd_model_patch', 'num_heads', 'patch_len', 'patch_stride',
    'padding_patch', 'Fix_pos_encode', 'Rel_pos_encode', 'dropout', 'pap_dropout', 'mpnn_order',
)
EXPERIMENT_COLUMNS = (
    'archive', 'run_id', 'run_status', 'dataset_status', 'started_at', 'finished_at',
    *SUMMARY_COLUMNS, *CONFIG_COLUMNS, 'artifact_dir', 'best_checkpoint', 'error', 'run_error',
)


@contextmanager
def atomic_output(path):
    """Publish a complete file by replacing it on the same filesystem."""
    with TemporaryDirectory(dir=path.parent, prefix=f'.{path.name}-') as directory:
        temporary_path = Path(directory) / path.name
        yield temporary_path
        temporary_path.replace(path)


def save_json(path, data):
    with atomic_output(path) as temporary_path:
        temporary_path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                                  encoding='utf-8')


def save_csv(path, columns, rows):
    with atomic_output(path) as temporary_path, temporary_path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def summary_row(metrics, key_metric=None):
    row = {name: metrics[name] for name in SUMMARY_COLUMNS if name in metrics}
    selection_metric = metrics.get('selection_metric', key_metric)
    if selection_metric is not None:
        row['selection_metric'] = selection_metric
    validation = metrics.get('validation')
    if isinstance(validation, dict) and selection_metric in validation:
        row['best_val_score'] = validation[selection_metric]
    for split, key in (('val', 'validation'), ('test', 'test')):
        values = metrics.get(key)
        if isinstance(values, dict):
            row.update({f'{split}_{name}': value for name, value in values.items() if name in METRICS})
    counts = metrics.get('sample_counts')
    if isinstance(counts, dict):
        row.update({f'{split}_samples': counts[split] for split in ('train', 'val', 'test') if split in counts})
    return row


def _read_json(path):
    try:
        with path.open(encoding='utf-8') as file:
            data = json.load(file)
        if isinstance(data, dict):
            return data
        logger.warning('Ignoring non-object JSON in %s', path)
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as error:
        logger.warning('Could not read %s: %s', path, error)
    return {}


def _read_config(path):
    config = _read_json(path)
    if 'stride' in config:
        config.setdefault('patch_stride', config['stride'])
    return config


def _read_summary(path):
    try:
        with path.open(newline='', encoding='utf-8') as file:
            return {row['dataset']: row for row in csv.DictReader(file)
                    if row.get('dataset') and row.get('test_accuracy') not in (None, '')}
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeError, csv.Error) as error:
        logger.warning('Could not read %s: %s', path, error)
        return {}


def _experiment_rows(output_dir, run_dir, dataset_name=None):
    config = _read_config(run_dir / 'configuration.json')
    state = _read_json(run_dir / 'run_status.json')
    summary = _read_summary(run_dir / 'summary.csv')
    dataset_states = state.get('datasets')
    if not isinstance(dataset_states, dict):
        dataset_states = {}
    configured = config.get('datasets')
    if not isinstance(configured, list):
        configured = []
    if dataset_name is None:
        archive = run_dir.parent.name
        datasets = dict.fromkeys(name for name in (*configured, *dataset_states, *summary) if isinstance(name, str))
    else:
        archive = run_dir.parent.parent.name
        datasets = (dataset_name,)

    rows = []
    for dataset in datasets:
        if dataset in ('', '.', '..') or '/' in dataset or '\\' in dataset:
            continue
        dataset_dir = run_dir / dataset if dataset_name is None else run_dir
        record = dataset_states.get(dataset, {})
        if not isinstance(record, dict):
            record = {}
        dataset_status = record.get('status', 'incomplete')
        error = record.get('error')
        if dataset_name is not None and 'datasets' not in state:
            dataset_status = state.get('dataset_status', state.get('status', 'incomplete'))
            if dataset_status in ('failed', 'interrupted'):
                error = state.get('error')
        metrics = _read_json(dataset_dir / 'metrics.json')
        completed = dataset in summary or metrics.get('status') == 'completed'
        completed = completed or ('best_epoch' in metrics and isinstance(metrics.get('test'), dict))
        dataset_config = _read_config(dataset_dir / 'configuration.json') if dataset_dir != run_dir else config
        merged_config = {**config, **dataset_config}
        row = {name: merged_config.get(name) for name in CONFIG_COLUMNS}
        row.update(
            archive=archive,
            run_id=run_dir.name,
            dataset=dataset,
            dataset_status='completed' if completed else dataset_status,
            started_at=state.get('started_at'),
            finished_at=state.get('finished_at'),
            artifact_dir=dataset_dir.relative_to(output_dir).as_posix(),
            error=error,
            run_error=state.get('error'),
        )
        if completed:
            row.update({name: value for name, value in summary.get(dataset, {}).items() if name in SUMMARY_COLUMNS})
            row.update(summary_row(metrics, row.get('selection_metric') or merged_config.get('key_metric')))
            row['dataset'] = dataset
        checkpoint = dataset_dir / 'checkpoints' / 'best.pth'
        if checkpoint.is_file():
            row['best_checkpoint'] = checkpoint.relative_to(output_dir).as_posix()
        rows.append(row)
    inferred = 'completed' if rows and all(row['dataset_status'] == 'completed' for row in rows) else 'incomplete'
    for row in rows:
        row['run_status'] = state.get('status', inferred)
    return rows


def summarize_experiments(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    markers = ('configuration.json', 'run_status.json', 'summary.csv')
    legacy_dirs = {path.parent for name in markers for path in output_dir.glob(f'*/*/{name}') if path.is_file()}
    dataset_run_dirs = {path.parent for name in (*markers, 'metrics.json')
                        for path in output_dir.glob(f'*/*/*/{name}')
                        if path.is_file() and path.parent.parent not in legacy_dirs}
    runs = [(run_dir, None) for run_dir in legacy_dirs]
    runs.extend((run_dir, run_dir.parent.name) for run_dir in dataset_run_dirs)
    runs.sort(key=lambda run: (run[0].name, run[0].parent.name, run[0].parent.parent.name), reverse=True)
    rows = [row for run_dir, dataset_name in runs for row in _experiment_rows(output_dir, run_dir, dataset_name)]
    path = output_dir / 'experiments.csv'
    save_csv(path, EXPERIMENT_COLUMNS, rows)
    return path, len(rows)
