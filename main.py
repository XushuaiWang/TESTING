import argparse
import csv
import logging
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader

from Dataset.uea_archive import dataset_names
from Models.model import model_factory, count_parameters
from Models.optimizers import RAdam
from Models.utils import load_model
from Training import evaluate, train_runner
from utils import Data_Loader, Initialization, dataset_class, save_json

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
    parser.add_argument('--single_dataset', default='Libras', help='Dataset name')
    parser.add_argument('--runs_number', type=boolean, default=False, help='Run every dataset (True or False)')
    parser.add_argument('--output_dir', type=Path, default=Path('Results'), help='Experiment output root')
    parser.add_argument('--normalize', '--Norm', dest='Norm', nargs='?', const=True, default=False, type=boolean,
                        help='Normalize UEA data using the training split')
    parser.add_argument('--val_ratio', type=float, default=0.2, help='Fraction of UEA training data for validation')

    parser.add_argument('--Net_Type', choices=('T', 'C-T'), default='C-T', help='Transformer or PatchMTSC')
    parser.add_argument('--emb_size', type=positive_int, default=64, help='Embedding width')
    parser.add_argument('--dim_ff', type=positive_int, default=128, help='Feed-forward layer width')
    parser.add_argument('--d_model_patch', type=positive_int, default=16, help='Patch embedding width')
    parser.add_argument('--num_heads', type=positive_int, default=8, help='Number of attention heads')
    parser.add_argument('--patch_len', type=positive_int, default=16, help='Patch length')
    parser.add_argument('--stride', type=positive_int, default=8, help='Patch stride')
    parser.add_argument('--padding_patch', choices=('end', 'None'), default='end', help='Patch padding mode')
    parser.add_argument('--Fix_pos_encode', choices=('tAPE', 'Learn', 'None'), default='tAPE')
    parser.add_argument('--Rel_pos_encode', choices=('eRPE', 'Vector', 'None'), default='eRPE')
    parser.add_argument('--dropout', type=float, default=0.3, help='Transformer dropout rate')
    parser.add_argument('--pap_dropout', type=float, default=0.0, help='Patch pooling dropout rate')
    parser.add_argument('--mpnn_order', type=positive_int, default=2,
                        help='Maximum message-passing order in each PatchMTSC MPNN branch')
    parser.add_argument('--graph_temperature', type=float, default=0.3,
                        help='Temperature for cosine graph weights in both MPNN branches')

    parser.add_argument('--epochs', type=positive_int, default=100, help='Number of training epochs')
    parser.add_argument('--batch_size', type=positive_int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--val_interval', type=positive_int, default=1,
                        help='Validate at this interval and at the final epoch')
    parser.add_argument('--key_metric', choices=('loss', 'accuracy', 'precision', 'recall', 'f1'), default='accuracy',
                        help='Validation metric for selecting the best checkpoint')
    parser.add_argument('--device', choices=('auto', 'mps', 'cpu', 'cuda'), default='auto',
                        help='Auto uses CUDA or MPS when available, otherwise CPU')
    parser.add_argument('--gpu', type=int, default=0, help='CUDA device index. Use -1 to force CPU in auto mode')
    parser.add_argument('--seed', type=int, default=1234, help='Training and UEA split seed')
    return parser


def run_dataset(config, dataset, device, run_dir):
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

    run_dir.mkdir()
    (run_dir / 'checkpoints').mkdir()
    save_json(run_dir / 'configuration.json', config)
    model = model_factory(config).to(device)
    optimizer = RAdam(model.parameters(), lr=config['lr'])
    logger.info('Training %s with %d parameters and split sizes %s', dataset, count_parameters(model),
                {split: len(loader.dataset) for split, loader in loaders.items()})
    best_path = train_runner(config, model, loaders['train'], loaders['val'], optimizer, device, run_dir)
    best = load_model(model, best_path)
    logger.info('Loaded best checkpoint from epoch %d for testing %s', best['epoch'], dataset)
    test_metrics, predictions = evaluate(model, loaders['test'], device, config['num_labels'], save_predictions=True)
    save_json(run_dir / 'metrics.json', {
        'dataset': dataset,
        'best_epoch': best['epoch'],
        'selection_metric': best['selection_metric'],
        'validation': best['validation'],
        'test': test_metrics,
    })

    targets = predictions['target']
    predicted = predictions['prediction']
    pd.DataFrame({
        'sample_id': predictions['sample_id'],
        'true_label': class_names[targets],
        'predicted_label': class_names[predicted],
        'confidence': predictions['confidence'],
    }).to_csv(run_dir / 'predictions.csv', index=False)
    matrix = confusion_matrix(targets, predicted, labels=np.arange(config['num_labels']))
    pd.DataFrame(matrix, index=pd.Index(class_names, name='true_label'), columns=class_names).to_csv(
        run_dir / 'confusion_matrix.csv'
    )
    logger.info('%s test loss %.5f, accuracy %.4f', dataset, test_metrics['loss'], test_metrics['accuracy'])

    return {
        'dataset': dataset,
        'best_epoch': best['epoch'],
        'selection_metric': best['selection_metric'],
        'best_val_score': best['validation'][best['selection_metric']],
        **{f'test_{name}': value for name, value in test_metrics.items()},
    }


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not 0 < args.val_ratio < 1:
        parser.error('--val_ratio must be between 0 and 1')
    if not 0 <= args.seed < 2**32:
        parser.error('--seed must be between 0 and 2**32 - 1')
    if not 0 < args.lr < float('inf'):
        parser.error('--lr must be positive')
    if not 0 < args.graph_temperature < float('inf'):
        parser.error('--graph_temperature must be positive and finite')
    if not 0 <= args.dropout < 1 or not 0 <= args.pap_dropout < 1:
        parser.error('dropout rates must be in [0, 1)')

    data_root = args.data_path
    if args.runs_number:
        problems = (dataset_names(data_root) if data_root.name == 'UEA'
                    else sorted(path.name for path in data_root.iterdir() if path.is_dir()))
    else:
        if not args.single_dataset or args.single_dataset in ('.', '..') or any(
            delimiter in args.single_dataset for delimiter in ('/', '\\')
        ):
            parser.error('--single_dataset must be a dataset name')
        problems = [args.single_dataset]
    if not problems:
        parser.error(f'no datasets found under {data_root}')

    config = dict(vars(args), data_path=str(data_root), output_dir=str(args.output_dir))
    device = Initialization(config)
    root = args.output_dir / data_root.name
    root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=f"{datetime.now():%Y%m%d-%H%M%S}-", dir=root))
    config['actual_device'] = str(device)
    save_json(run_dir / 'configuration.json', dict(config, datasets=problems))
    columns = ['dataset', 'best_epoch', 'selection_metric', 'best_val_score', 'test_loss', 'test_accuracy',
               'test_precision', 'test_recall', 'test_f1']
    with (run_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as summary:
        rows = csv.DictWriter(summary, fieldnames=columns)
        rows.writeheader()
        summary.flush()
        for dataset in problems:
            rows.writerow(run_dataset(config, dataset, device, run_dir / dataset))
            summary.flush()

    logger.info('Saved experiment results to %s', run_dir)


if __name__ == '__main__':
    logging.basicConfig(format='%(asctime)s | %(levelname)s : %(message)s', level=logging.INFO)
    main()
