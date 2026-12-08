import csv
import logging
import math

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from Models.analysis import classification_metrics
from Models.utils import save_model

logger = logging.getLogger(__name__)


def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    for inputs, labels, _ in loader:
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs.to(device))
        loss = F.cross_entropy(logits, labels)
        batch_loss = loss.item()
        if not math.isfinite(batch_loss):
            raise RuntimeError('Training loss is not finite.')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=4.0)
        optimizer.step()

        total_loss += batch_loss * len(labels)
        correct += (logits.detach().argmax(dim=1) == labels).sum().item()

    size = len(loader.dataset)
    return {'loss': total_loss / size, 'accuracy': correct / size}


@torch.inference_mode()
def evaluate(model, loader, device, num_classes, save_predictions=False):
    model.eval()
    total_loss = 0.0
    targets, predictions = [], []
    sample_ids, confidences = [], []
    for inputs, labels, indices in loader:
        logits = model(inputs.to(device))
        total_loss += F.cross_entropy(logits, labels.to(device), reduction='sum').item()
        targets.append(labels.numpy())
        predictions.append(logits.argmax(dim=1).cpu().numpy())
        if save_predictions:
            sample_ids.append(indices.numpy())
            confidences.append(logits.softmax(dim=1).amax(dim=1).cpu().numpy())

    targets = np.concatenate(targets)
    predictions = np.concatenate(predictions)
    loss = total_loss / len(targets)
    if not math.isfinite(loss):
        raise RuntimeError('Evaluation loss is not finite.')
    metrics = {'loss': loss, **classification_metrics(targets, predictions, num_classes)}
    if not save_predictions:
        return metrics, None
    return metrics, {
        'sample_id': np.concatenate(sample_ids),
        'target': targets,
        'prediction': predictions,
        'confidence': np.concatenate(confidences),
    }


def train_runner(config, model, train_loader, val_loader, optimizer, device, run_dir):
    """Train for the requested epochs and select a checkpoint using validation only."""
    checkpoint_dir = run_dir / 'checkpoints'
    best_path = checkpoint_dir / 'best.pth'
    last_path = checkpoint_dir / 'last.pth'
    key_metric = config['key_metric']
    best_score = math.inf if key_metric == 'loss' else -math.inf
    columns = ['epoch', 'train_loss', 'train_accuracy', 'val_loss', 'val_accuracy',
               'val_precision', 'val_recall', 'val_f1']

    with (run_dir / 'history.csv').open('w', newline='', encoding='utf-8') as history, \
            SummaryWriter(str(run_dir / 'tensorboard')) as writer:
        rows = csv.DictWriter(history, fieldnames=columns)
        rows.writeheader()
        for epoch in range(1, config['epochs'] + 1):
            train_metrics = train_epoch(model, train_loader, optimizer, device)
            for name, value in train_metrics.items():
                writer.add_scalar(f'train/{name}', value, epoch)
            row = {'epoch': epoch, **{f'train_{key}': value for key, value in train_metrics.items()}}
            logger.info('Epoch %d/%d training loss %.5f, accuracy %.4f',
                        epoch, config['epochs'], train_metrics['loss'], train_metrics['accuracy'])

            val_metrics = None
            improved = False
            if epoch % config['val_interval'] == 0 or epoch == config['epochs']:
                val_metrics, _ = evaluate(model, val_loader, device, config['num_labels'])
                for name, value in val_metrics.items():
                    writer.add_scalar(f'validation/{name}', value, epoch)
                row.update({f'val_{key}': value for key, value in val_metrics.items()})
                score = val_metrics[key_metric]
                improved = score < best_score if key_metric == 'loss' else score > best_score
                logger.info('Epoch %d validation %s %.5f', epoch, key_metric, score)

            save_model(last_path, epoch, model, optimizer, val_metrics, key_metric)
            if improved:
                save_model(best_path, epoch, model, optimizer, val_metrics, key_metric)
                best_score = score
                logger.info('Saved best checkpoint at epoch %d', epoch)

            rows.writerow(row)
            history.flush()

    return best_path
