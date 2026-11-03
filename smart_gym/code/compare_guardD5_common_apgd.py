#!/usr/bin/env python3
"""Frozen, common APGD-CE evaluation: Original D1, Smart D1, Guard-Aware D5.

Matches the original compare_independent_apgd.py evaluator settings used in Slide 7.
No training, no model selection, no overwriting of training results.
"""
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/scratch/project_2021781/adversarial-gym-research/AICCO')
SMART = ROOT / 'EVOLEARN-Smart-Adversarial-Gym'
ORIGINAL = ROOT / 'EVOLEARN-Adversarial-Gym'
COMPANION = ROOT / 'EVOLEARN-Explaining-Adversarial-Attacks' / 'code'
DATAFILE = ORIGINAL / '.reproduction/data/pneumoniamnist_128.npz'
OUT = SMART / 'results/common_apgd_original_smart_guardD5_seed42'

EPSILONS = [0.0, 1.0, 2.0, 4.0]  # pixel units /255
STEPS = 40
RESTARTS = 1
BATCH_SIZE = 32
SEED = 20261028  # exact seed schedule from Slide 7 comparison script
DEVICE = 'cuda'

CASES = [
    ('Original D1', SMART / 'results/original_gym_reproduction_seed42', 1),
    ('Smart D1', SMART / 'results/smart_gym_compact_seed42_full', 1),
    ('Guard-Aware D5', SMART / 'results/smart_gym_guard_aware_compact_5sessions_seed42', 5),
]


def sha256(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def scores(logits, labels, initially_correct):
    pred = (logits >= 0).astype(np.int64)
    result = {}
    for label, name in [(0, 'normal'), (1, 'pneumonia')]:
        mask = labels == label
        result['recall_' + name] = float(np.mean(pred[mask] == label))
        eligible = mask & initially_correct
        result['asr_' + name] = (float(np.mean(pred[eligible] != label))
                                 if np.any(eligible) else None)
        result['eligible_' + name] = int(eligible.sum())
    result['balanced_accuracy'] = (result['recall_normal'] + result['recall_pneumonia']) / 2
    result['accuracy'] = float(np.mean(pred == labels))
    return result


def clean_logits(model, x):
    z = []
    with torch.inference_mode():
        for start in range(0, len(x), BATCH_SIZE):
            z.append(model(x[start:start + BATCH_SIZE].to(DEVICE)).reshape(-1).cpu().numpy())
    return np.concatenate(z)


def main():
    # Check all required files BEFORE allocating an output directory or attacking.
    for p in [COMPANION / 'run_study.py', SMART / 'code/smart_attack.py', DATAFILE]:
        if not p.is_file():
            raise FileNotFoundError(f'Missing required file: {p}')
    checkpoints = []
    for label, folder, expected_session in CASES:
        selection_path = folder / 'compact_cnn_selection.json'
        ckpt = folder / 'checkpoints' / f'compact_cnn_D{expected_session}.pt'
        if not selection_path.is_file():
            raise FileNotFoundError(f'Missing selection: {selection_path}')
        if not ckpt.is_file():
            raise FileNotFoundError(f'Missing checkpoint: {ckpt}')
        selected = json.loads(selection_path.read_text())['selected_session']
        if selected != expected_session:
            raise RuntimeError(f'{label}: selection JSON says D{selected}, not D{expected_session}. '
                               'Inspect the run before comparing checkpoints.')
        checkpoints.append((label, ckpt))
        print(f'FOUND {label}: {ckpt}', flush=True)
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f'Output directory already contains files; will not overwrite: {OUT}')
    if not torch.cuda.is_available():
        raise RuntimeError('Please launch a GPU-enabled CSC Roihu Jupyter session (CUDA unavailable).')

    # Import exactly the architecture and APGD helper used in the earlier evaluation.
    sys.path.insert(0, str(COMPANION))
    sys.path.insert(0, str(SMART / 'vendor'))
    sys.path.insert(0, str(SMART / 'code'))
    import run_study as study
    from smart_attack import apgd_ce_attack

    torch.set_num_threads(4)
    data = study.load_data(DATAFILE)
    images, labels = data['test']
    x = torch.from_numpy(images[:, None].astype(np.float32) / 255.0)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    assert len(x) == len(y) == 624, 'Expected the same 624 official test images as Slide 7.'
    assert np.array_equal(np.unique(y), np.array([0, 1]))

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    begin = time.perf_counter()
    for label, checkpoint in checkpoints:
        cp = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if cp.get('name') != 'compact_cnn':
            raise ValueError(f'{label}: unexpected checkpoint architecture {cp.get("name")}')
        model = study.BinaryModel('compact_cnn', **cp['norm']).to(DEVICE)
        model.load_state_dict(cp['state_dict'], strict=True)
        model.eval().requires_grad_(False)
        z0 = clean_logits(model, x)
        initially_correct = ((z0 >= 0).astype(np.int64) == y)
        print(f'\nEVALUATING {label}', flush=True)

        for eps in EPSILONS:
            started = time.perf_counter()
            if eps == 0:
                logits = z0.copy()
                max_linf = 0.0
            else:
                attacked_logits = []
                max_linf = 0.0
                for lo in range(0, len(y), BATCH_SIZE):
                    hi = min(lo + BATCH_SIZE, len(y))
                    xx = x[lo:hi].to(DEVICE)
                    yy = torch.as_tensor(y[lo:hi], dtype=torch.long, device=DEVICE)
                    attack_seed = SEED + int(round(eps * 1000)) + lo
                    adv = apgd_ce_attack(model, xx, yy, epsilon_255=eps,
                                         seed=attack_seed, n_iter=STEPS,
                                         n_restarts=RESTARTS)
                    max_linf = max(max_linf, float((adv - xx).abs().max().item() * 255))
                    with torch.inference_mode():
                        attacked_logits.append(model(adv).reshape(-1).cpu().numpy())
                logits = np.concatenate(attacked_logits)
                if max_linf > eps + 1e-3:
                    raise AssertionError(f'Attack exceeded epsilon: {max_linf} vs {eps}')

            row = {'method': label, 'model': 'compact_cnn',
                   'checkpoint': checkpoint.name, 'epsilon_255': eps,
                   'n_test': len(y), 'max_realized_linf_255': max_linf,
                   'elapsed_attack_seconds': time.perf_counter() - started,
                   **scores(logits, y, initially_correct)}
            rows.append(row)
            print(f'  epsilon={eps:g}/255  BA={row["balanced_accuracy"]*100:.2f}% '
                  f'Normal={row["recall_normal"]*100:.2f}% '
                  f'Pneumonia={row["recall_pneumonia"]*100:.2f}%', flush=True)
        del model
        torch.cuda.empty_cache()

    curve_file = OUT / 'shared_apgd_test_curves.csv'
    with curve_file.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    protocol = {
        'evaluation': 'Same APGD-CE test protocol/seed as compare_independent_apgd.py (Slide 7)',
        'models': [label for label, _ in checkpoints],
        'epsilons_255': EPSILONS, 'steps': STEPS, 'restarts': RESTARTS,
        'batch_size': BATCH_SIZE, 'seed': SEED, 'n_test': len(y),
        'dataset_sha256': sha256(DATAFILE),
        'checkpoint_sha256': {label: sha256(p) for label, p in checkpoints},
        'elapsed_seconds': time.perf_counter() - begin,
        'warning': 'Test split was examined earlier. Do not tune methods/checkpoint choices on these results.',
        'torch_version': torch.__version__,
    }
    (OUT / 'evaluation_protocol.json').write_text(json.dumps(protocol, indent=2))

    print('\nFINAL COMPARISON (balanced accuracy, %)', flush=True)
    print('Model             Clean    1/255    2/255    4/255    Mean(1,2,4)', flush=True)
    for label, _ in checkpoints:
        rr = {r['epsilon_255']: r for r in rows if r['method'] == label}
        mean = np.mean([rr[e]['balanced_accuracy'] for e in [1.0, 2.0, 4.0]])
        print(f'{label:17s} ' + ' '.join(f'{rr[e]["balanced_accuracy"]*100:7.2f}'
                                         for e in EPSILONS) + f'    {mean*100:7.2f}', flush=True)
    print(f'\nSUCCESS. Saved CSV: {curve_file}', flush=True)
    print(f'Protocol and hashes: {OUT / "evaluation_protocol.json"}', flush=True)


if __name__ == '__main__':
    main()
