#!/usr/bin/env python3
"""Reproducible control-panel evaluation for Smart Gym (no defender training)."""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    root = a.root.resolve()
    smart = root / 'EVOLEARN-Smart-Adversarial-Gym'
    original = root / 'EVOLEARN-Adversarial-Gym'
    base = smart / 'results/baseline_seed42'
    checkpoint = base / 'checkpoints/compact_cnn_D0.pt'
    split_file = base / 'split.json'
    data_file = original / '.reproduction/data/pneumoniamnist_128.npz'
    companion = root / 'EVOLEARN-Explaining-Adversarial-Attacks/code/run_study.py'
    for file in (checkpoint, split_file, data_file, companion):
        if not file.is_file():
            raise FileNotFoundError(file)
    if a.out.exists() and any(a.out.iterdir()):
        raise FileExistsError(f'Output folder not empty: {a.out}')
    a.out.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(smart/'vendor'), str(smart/'code')]
    from smart_controller import ClassAwareAPGDController, ControllerConfig
    spec = importlib.util.spec_from_file_location('study_module', companion)
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)

    if not torch.cuda.is_available():
        raise RuntimeError('GPU required')
    torch.set_num_threads(4)
    study.seed_all(a.seed)
    ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = study.BinaryModel(ck['name'], **ck['norm']).cuda().eval()
    model.load_state_dict(ck['state_dict'])
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    data = study.load_data(data_file)
    train_images, train_labels = data['train']
    y = np.asarray(train_labels).reshape(-1).astype(np.int64)
    splits = json.loads(split_file.read_text())
    ids = np.asarray(splits['control_panel_indices'], dtype=np.int64)
    x_control = torch.from_numpy(train_images[ids, None].astype(np.float32) / 255)
    y_control = y[ids]
    cfg = ControllerConfig(seed=a.seed)
    controller = ClassAwareAPGDController(cfg)
    summary = controller.select_budget(model, x_control, y_control, a.out)
    summary['checkpoint_sha256'] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    summary['split_sha256'] = hashlib.sha256(split_file.read_bytes()).hexdigest()
    summary['controller_type'] = 'class-aware selective APGD-CE'
    summary['warning'] = ('Controller-only diagnostic on the original Gym control panel. '
                          'No defender training, feedback, clean guards, or final test run.')
    (a.out/'controller_summary.json').write_text(json.dumps(summary,indent=2))
    print('\nSELECTED EPSILON:', summary['selected_epsilon_255'])
    print('CONTROL RESULTS:', a.out)
    print('NOTE: No model training was performed.')

if __name__ == '__main__':
    main()
