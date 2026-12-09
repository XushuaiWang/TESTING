import argparse
import logging
from datetime import datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader

from Dataset.uea_archive import dataset_names
from experiment_results import SUMMARY_COLUMNS, atomic_output, save_csv, save_json, summarize_experiments, summary_row
from Models.model import model_factory, count_parameters
from Models.optimizers import RAdam
from Models.utils import load_model
from Training import evaluate, train_runner
from utils import Data_Loader, Initialization, dataset_class

logger = logging.getLogger(__name__)


def boolean(value):
    value = value.lower()
    if value not in ('true', 'false'):
        raise argparse.ArgumentTypeError('expected True or False')
    return value == 'true'


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return number


def build_parser():
    parser = argparse.ArgumentParser(description='Train and evaluate PatchMTSC.')
    parser.add_argument('--data_path', type=Path, default=Path('Dataset/UEA'),
                        choices=(Path('Dataset/UEA'), Path('Dataset/Segmentation')))
    parser.add_argument('--datasets', nargs='+', metavar='NAME',
                        help='Dataset names separated by spaces or commas, or all')
    parser.add_argument('--single_dataset', default='Epilepsy', help='Default dataset when --datasets is omitted')
    parser.add_argument('--runs_number', type=boolean, default=False,
                        help='Run every dataset when --datasets is omitted (True or False)')
    parser.add_argument('--output_dir', type=Path, default=Path('Results'), help='Experiment output root')
    parser.add_argument('--summarize_results', action='store_true',
                        help='Rebuild experiments.csv from saved runs under the output root')
    parser.add_argument('--normalize', '--Norm', dest='Norm', nargs='?', const=True, default=False, type=boolean,
                        help='Normalize UEA data using the training split')
    parser.add_argument('--val_ratio', type=float, default=0.2, help='Fraction of UEA training data for validation')

    parser.add_argument('--Net_Type', choices=('T', 'C-T'), default='C-T', help='Transformer or PatchMTSC')
    parser.add_argument('--emb_size', type=positive_int, default=64, help='Embedding width')
    parser.add_argument('--dim_ff', type=positive_int, default=128, help='Feed-forward layer width')
    parser.add_argument('--d_model_patch', type=positive_int, default=16, help='Patch embedding width')
    parser.add_argument('--num_heads', type=positive_int, default=4, help='Number of attention heads')
    parser.add_argument('--patch_len', type=positive_int, default=16, help='Patch length')
    parser.add_argument('--stride', type=positive_int, default=4, help='Patch stride')
    parser.add_argument('--padding_patch', choices=('end', 'None'), default='end', help='Patch padding mode')
    parser.add_argument('--Fix_pos_encode', choices=('tAPE', 'Learn', 'None'), default='tAPE')
    parser.add_argument('--Rel_pos_encode', choices=('eRPE', 'Vector', 'None'), default='eRPE')
    parser.add_argument('--dropout', type=float, default=0.1, help='Transformer dropout rate')
    parser.add_argument('--pap_dropout', type=float, default=0.0, help='Patch pooling dropout rate')
    parser.add_argument('--mpnn_order', type=positive_int, default=2,
                        help='Maximum message-passing order in each PatchMTSC MPNN branch')

    parser.add_argument('--epochs', type=positive_int, default=100, help='Number of training epochs')
    parser.add_argument('--batch_size', type=positive_int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--val_interval', type=positive_int, default=1,
                        help='Validate at this interval and at the final epoch')
    parser.add_argument('--key_metric', choices=('loss', 'accuracy', 'precision', 'recall', 'f1'), default='loss',
                        help='Validation metric for selecting the best checkpoint')
    parser.add_argument('--device', choices=('auto', 'mps', 'cpu', 'cuda'), default='auto',
                        help='Auto uses CUDA or MPS when available, otherwise CPU')
    parser.add_argument('--gpu', type=int, default=0, help='CUDA device index. Use -1 to force CPU in auto mode')
    parser.add_argument('--seed', type=int, default=1234, help='Training and UEA split seed')
    return parser


def select_datasets(data_root, requested):
    names = [name.strip() for name in requested]
    if any(not name or name in ('.', '..') or '/' in name or '\\' in name for name in names):
        raise ValueError('Use non-empty dataset names without path separators')

    if any(name.casefold() == 'all' for name in names):
        if len(names) != 1:
            raise ValueError('Use all by itself to select every dataset')
        if data_root.name == 'UEA':
            names = dataset_names(data_root)
        elif data_root.is_dir():
            names = sorted(path.name for path in data_root.iterdir() if path.is_dir())
        else:
            names = []

    if not names:
        raise ValueError(f'No datasets found under {data_root}')
    return list(dict.fromkeys(names))


def run_dataset(config, dataset, device, run_dir):
    started = perf_counter()
    config = dict(config, dataset=dataset, data_dir=str(Path(config['data_path']) / dataset))
    logger.info('Loading %s', dataset)
    data = Data_Loader(config)
    splits = ('train', 'val', 'test')
    if any(data[f'{split}_label'] is None or len(data[f'{split}_label']) == 0 for split in splits):
        raise ValueError(f'{dataset} needs nonempty training, validation and test splits.')

    encoder = LabelEncoder().fit(np.concatenate((data['train_label'], data['val_label'])))
    class_names = encoder.classes_
    config['class_names'] = class_names.tolist()
    config['Data_shape'] = data['train_data'].shape
    config['num_labels'] = len(class_names)

    torch.manual_seed(config['seed'])
    generator = torch.Generator().manual_seed(config['seed'])
    loaders = {}
    for split in splits:
        split_data = dataset_class(data[f'{split}_data'], encoder.transform(data[f'{split}_label']))
        loaders[split] = DataLoader(
            split_data,
            batch_size=config['batch_size'],
            shuffle=split == 'train',
            generator=generator if split == 'train' else None,
            pin_memory=device.type == 'cuda',
        )

    (run_dir / 'checkpoints').mkdir()
    save_json(run_dir / 'configuration.json', config)
    model = model_factory(config).to(device)
    optimizer = RAdam(model.parameters(), lr=config['lr'])
    parameter_count = count_parameters(model)
    sample_counts = {split: len(loader.dataset) for split, loader in loaders.items()}
    logger.info('Training %s with %d parameters and split sizes %s', dataset, parameter_count, sample_counts)
    train_started = perf_counter()
    best_path = train_runner(config, model, loaders['train'], loaders['val'], optimizer, device, run_dir)
    train_seconds = perf_counter() - train_started
    best = load_model(model, best_path)
    logger.info('Loaded best checkpoint from epoch %d for testing %s', best['epoch'], dataset)
    test_started = perf_counter()
    test_metrics, predictions = evaluate(model, loaders['test'], device, config['num_labels'], save_predictions=True)
    test_seconds = perf_counter() - test_started

    targets = predictions['target']
    predicted = predictions['prediction']
    with atomic_output(run_dir / 'predictions.csv') as path:
        pd.DataFrame({
            'sample_id': predictions['sample_id'],
            'true_label': class_names[targets],
            'predicted_label': class_names[predicted],
            'confidence': predictions['confidence'],
        }).to_csv(path, index=False)
    matrix = confusion_matrix(targets, predicted, labels=np.arange(config['num_labels']))
    with atomic_output(run_dir / 'confusion_matrix.csv') as path:
        pd.DataFrame(matrix, index=pd.Index(class_names, name='true_label'), columns=class_names).to_csv(path)
    metrics = {
        'dataset': dataset,
        'status': 'completed',
        'best_epoch': best['epoch'],
        'selection_metric': best['selection_metric'],
        'validation': best['validation'],
        'test': test_metrics,
        'parameter_count': parameter_count,
        'sample_counts': sample_counts,
        'train_seconds': round(train_seconds, 3),
        'test_seconds': round(test_seconds, 3),
        'elapsed_seconds': round(perf_counter() - started, 3),
    }
    save_json(run_dir / 'metrics.json', metrics)
    logger.info('%s test loss %.5f, accuracy %.4f', dataset, test_metrics['loss'], test_metrics['accuracy'])
    return summary_row(metrics)


def timestamp():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def save_run_status(run_dir, run_status, dataset, record):
    save_json(run_dir / 'run_status.json', dict(run_status, datasets={dataset: record}))


def run_experiment(config, datasets, archive_dir):
    started_at = datetime.now().astimezone()
    run_id = f'{started_at:%Y%m%d-%H%M%S}-{uuid4().hex[:8]}'
    config = dict(config, datasets=datasets)
    states = {dataset: {'status': 'pending'} for dataset in datasets}
    run_status = {
        'status': 'running',
        'started_at': started_at.isoformat(timespec='seconds'),
        'finished_at': None,
    }
    run_dirs = {}

    active = None
    try:
        for dataset in datasets:
            run_dir = archive_dir / dataset / run_id
            run_dir.mkdir(parents=True)
            run_dirs[dataset] = run_dir
            save_run_status(run_dir, run_status, dataset, states[dataset])
            save_json(run_dir / 'configuration.json', dict(config, dataset=dataset))
            save_csv(run_dir / 'summary.csv', SUMMARY_COLUMNS, [])

        device = Initialization(config)
        config['actual_device'] = str(device)

        for dataset, run_dir in run_dirs.items():
            active = dataset
            states[dataset] = {'status': 'running'}
            save_run_status(run_dir, run_status, dataset, states[dataset])
            row = run_dataset(config, dataset, device, run_dir)
            save_csv(run_dir / 'summary.csv', SUMMARY_COLUMNS, [row])
            states[dataset] = {'status': 'completed'}
            active = None
            save_run_status(run_dir, run_status, dataset, states[dataset])
            logger.info('Saved %s results to %s', dataset, run_dir)
    except (Exception, KeyboardInterrupt) as error:
        status = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
        description = f'{type(error).__name__}: {error}' if str(error) else type(error).__name__
        run_status.update(status=status, error=description)
        if active is not None:
            states[active] = {'status': status, 'error': description}
        raise
    else:
        run_status['status'] = 'completed'
    finally:
        run_status['finished_at'] = timestamp()
        for dataset, run_dir in run_dirs.items():
            try:
                save_run_status(run_dir, run_status, dataset, states[dataset])
            except OSError:
                if run_status['status'] == 'completed':
                    raise
                logger.exception('Could not write experiment status to %s', run_dir)


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.summarize_results:
        path, count = summarize_experiments(args.output_dir)
        logger.info('Saved %d experiment rows to %s', count, path)
        return
    if not 0 < args.val_ratio < 1:
        parser.error('--val_ratio must be between 0 and 1')
    if not 0 <= args.seed < 2**32:
        parser.error('--seed must be between 0 and 2**32 - 1')
    if not 0 < args.lr < float('inf'):
        parser.error('--lr must be positive')
    if not 0 <= args.dropout < 1 or not 0 <= args.pap_dropout < 1:
        parser.error('dropout rates must be in [0, 1)')

    data_root = args.data_path
    if args.datasets is not None:
        requested = [name for token in args.datasets for name in token.split(',')]
    else:
        requested = ['all'] if args.runs_number else [args.single_dataset]
    try:
        datasets = select_datasets(data_root, requested)
    except ValueError as error:
        parser.error(str(error))

    config = dict(vars(args), data_path=str(data_root), output_dir=str(args.output_dir))
    run_experiment(config, datasets, args.output_dir / data_root.name)


if __name__ == '__main__':
    logging.basicConfig(format='%(asctime)s | %(levelname)s : %(message)s', level=logging.INFO)
    main()
