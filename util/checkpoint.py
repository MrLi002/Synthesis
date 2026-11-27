"""Official Large checkpoint loading and complete training-state persistence."""
import os
from pathlib import Path
import random
import numpy as np
import torch


def read_checkpoint(path):
    # Training checkpoints contain Python/NumPy RNG states. Load trusted files.
    return torch.load(path, map_location='cpu', weights_only=False)


# 新增模块：从旧权重（含官方权重）初始化时允许缺失，保持零初始化
NEW_MODULE_PREFIXES = ('heads.', 'transformer.aux_inject.')


def load_weights(model, checkpoint, *, allow_synthesis_upgrade=False):
    state = checkpoint
    for key in ('model', 'model_state_dict', 'state_dict'):
        if isinstance(state, dict) and key in state:
            state = state[key]
            break
    if not isinstance(state, dict):
        raise ValueError('Expected a state dict or a checkpoint with model/model_state_dict/state_dict')
    expected = model.state_dict()
    clean, dropped = {}, []
    for key, value in state.items():
        while key.startswith('module.'):
            key = key[7:]
        # These source layers are registered but never called; they are removed.
        if key.startswith(('conv_list.', 'flownet.corr_refinement.3.')):
            dropped.append(key)
            continue
        # blend 输出头的模型没有原来的整图回归层 last_conv0/1/2
        if allow_synthesis_upgrade and key.startswith('transformer.last_conv') and key not in expected:
            dropped.append(key)
            continue
        clean[key] = value
    missing = [key for key in expected if key not in clean]
    unexpected = [key for key in clean if key not in expected]
    required_missing = [key for key in missing
                        if not (allow_synthesis_upgrade and key.startswith(NEW_MODULE_PREFIXES))]
    if required_missing or unexpected:
        raise KeyError(f'Checkpoint does not match model: missing {required_missing[:5]}, unexpected {unexpected[:5]}')
    model.load_state_dict(clean, strict=not missing)
    if missing:
        print(f'Kept initialization for {len(missing)} new synthesis parameter tensors')
    return dropped


def atomic_save(checkpoint, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    torch.save(checkpoint, temporary)
    os.replace(temporary, path)


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state.get('cuda') is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])
