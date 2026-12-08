import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from Dataset import load_segment_data, load_UEA_data

logger = logging.getLogger(__name__)


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def Initialization(config):
    device_type = config.get('device', 'auto')
    gpu_index = int(config['gpu'])
    if device_type == 'auto':
        if gpu_index == -1:
            device_type = 'cpu'
        elif torch.cuda.is_available():
            device_type = 'cuda'
        elif torch.backends.mps.is_available():
            device_type = 'mps'
        else:
            device_type = 'cpu'

    if device_type == 'cuda':
        if not 0 <= gpu_index < torch.cuda.device_count():
            raise RuntimeError(f'CUDA device {gpu_index} is unavailable. Check --gpu or use --device cpu.')
        device = torch.device('cuda', gpu_index)
    else:
        if device_type == 'mps' and not torch.backends.mps.is_available():
            raise RuntimeError('MPS is unavailable. Select --device cpu to train on the CPU.')
        device = torch.device(device_type)

    logger.info('Using device: %s', device)
    return device


def Data_Loader(config):
    if Path(config['data_dir']).parent.name == 'Segmentation':
        return load_segment_data.load(config)
    return load_UEA_data.load(config)


class dataset_class(Dataset):
    def __init__(self, data, labels):
        self.features = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32))
        self.labels = torch.from_numpy(np.ascontiguousarray(labels, dtype=np.int64))

    def __getitem__(self, index):
        return self.features[index], self.labels[index], index

    def __len__(self):
        return len(self.labels)
