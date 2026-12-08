from pathlib import Path
from tempfile import TemporaryDirectory

import torch


def save_model(path, epoch, model, optimizer=None, validation=None, selection_metric=None):
    state = model.module.state_dict() if isinstance(model, torch.nn.DataParallel) else model.state_dict()
    checkpoint = {
        'epoch': epoch,
        'state_dict': state,
        'validation': validation,
        'selection_metric': selection_metric,
    }
    if optimizer is not None:
        checkpoint['optimizer'] = optimizer.state_dict()

    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary_path = Path(directory) / path.name
        torch.save(checkpoint, temporary_path)
        temporary_path.replace(path)


def load_model(model, path, optimizer=None):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    target = model.module if isinstance(model, torch.nn.DataParallel) else model
    target.load_state_dict(checkpoint['state_dict'])
    if optimizer is not None and 'optimizer' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
    return checkpoint
