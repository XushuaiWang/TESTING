from itertools import count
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
    weights = checkpoint['state_dict']
    target.load_state_dict(weights)
    if optimizer is not None and 'optimizer' in checkpoint:
        optimizer_state = checkpoint['optimizer']
        added_parameters = {id(p) for name, p in target.named_parameters() if name not in weights}
        if added_parameters:
            optimizer_state = _add_optimizer_parameters(optimizer, optimizer_state, added_parameters)
        optimizer.load_state_dict(optimizer_state)
    return checkpoint


def _add_optimizer_parameters(optimizer, saved, added_parameters):
    """Restore existing optimizer slots and give new parameters empty state."""
    saved_groups = saved['param_groups']
    if len(saved_groups) != len(optimizer.param_groups):
        raise ValueError('The checkpoint uses a different number of optimizer groups.')
    new_ids = count(max((index for group in saved_groups for index in group['params']), default=-1) + 1)
    groups = []
    for previous, current in zip(saved_groups, optimizer.param_groups):
        added = [id(parameter) in added_parameters for parameter in current['params']]
        if len(previous['params']) != len(added) - sum(added):
            raise ValueError('Optimizer groups must match the checkpoint apart from the added parameters.')
        old_ids = iter(previous['params'])
        ids = [next(new_ids) if is_new else next(old_ids) for is_new in added]
        groups.append(dict(previous, params=ids))
    return dict(saved, param_groups=groups)
