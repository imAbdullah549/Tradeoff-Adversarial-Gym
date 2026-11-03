#!/usr/bin/env python3
"""Reproduce the original Gym's Compact CNN D0 baseline, without Gym coaching.

Uses the original run_gym.py prep_split and Runner.train_baseline unchanged.
Run on Roihu's GPU node; writes all outputs to a dedicated directory.
"""
import argparse
import hashlib
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def import_script(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True, help='AICCO repository folder')
    p.add_argument('--out', type=Path, required=True, help='Fresh, dedicated baseline results folder')
    a = p.parse_args()
    root = a.root.resolve()
    out = a.out.resolve()
    original = root / 'EVOLEARN-Adversarial-Gym'
    companion = root / 'EVOLEARN-Explaining-Adversarial-Attacks' / 'code' / 'run_study.py'
    gym_file = original / 'code' / 'run_gym.py'
    dataset = original / '.reproduction' / 'data' / 'pneumoniamnist_128.npz'
    for required in (companion, gym_file, dataset):
        if not required.is_file():
            raise FileNotFoundError(required)
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU detected; launch the Roihu GPU Jupyter session.')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output folder is not empty: {out}. Use a new run folder to avoid overwriting evidence.')
    for folder in ('checkpoints', 'clean_logits'):
        (out / folder).mkdir(parents=True, exist_ok=True)

    gym = import_script(gym_file, 'gym_original_baseline')
    study = import_script(companion, 'study_original_baseline')
    torch.set_num_threads(4)
    study.seed_all(42)
    started = time.perf_counter()
    print('Device:', torch.cuda.get_device_name(0), flush=True)
    data = study.load_data(dataset)
    T, P, C, V, norm, priorities = gym.prep_split(data, out)
    image_train, label_train = data['train']
    image_val, label_val = data['val']
    ti = torch.from_numpy(image_train[T, None].astype(np.float32) / 255.0)
    ty = label_train[T].astype(np.int64)
    vi = torch.from_numpy(image_val[V, None].astype(np.float32) / 255.0)
    vy = label_val[V].astype(np.int64)

    runner = gym.Runner(SimpleNamespace(out=out, scratch=out / 'scratch'), study)
    model = runner.train_baseline('compact_cnn', ti, ty, vi, vy, norm)
    clean, _, _ = runner.clean_metrics(model, data, T, P, V, 'compact_cnn_D0')
    runner.flush()
    metadata = {
        'status': 'baseline_only_complete',
        'method': 'Exact original Gym prep_split and Runner.train_baseline',
        'model': 'compact_cnn', 'seed': 42,
        'baseline_epochs': 10,
        'source_gym_sha256': sha256_file(gym_file),
        'source_companion_sha256': sha256_file(companion),
        'dataset_sha256': sha256_file(dataset),
        'python': platform.python_version(),
        'torch': torch.__version__,
        'gpu': torch.cuda.get_device_name(0),
        'normalization': norm,
        'split_size': {'train_fit': len(T), 'pool': len(P), 'control': len(C), 'validation': len(V)},
        'clean_metrics': clean,
        'elapsed_seconds': time.perf_counter() - started,
        'checkpoint': str(out / 'checkpoints' / 'compact_cnn_D0.pt'),
    }
    (out / 'baseline_summary.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('\nBASELINE FINISHED', flush=True)
    print('Checkpoint:', metadata['checkpoint'], flush=True)
    print('Validation balanced accuracy:', clean['V']['balanced_accuracy'], flush=True)
    print('Summary:', out / 'baseline_summary.json', flush=True)


if __name__ == '__main__':
    main()
