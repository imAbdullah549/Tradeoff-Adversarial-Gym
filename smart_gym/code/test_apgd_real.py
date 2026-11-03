#!/usr/bin/env python3
"""Small reproducible APGD-CE smoke test on the trained Compact CNN.

Uses the original Gym control-panel indices, never the final test set.
This is a diagnostic run, not a paper-level robustness evaluation.
"""
import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epsilon", type=float, default=2.0)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--restarts", type=int, default=1)
    p.add_argument("--per-class", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    root = a.root.resolve()
    smart = root / "EVOLEARN-Smart-Adversarial-Gym"
    original = root / "EVOLEARN-Adversarial-Gym"
    companion = root / "EVOLEARN-Explaining-Adversarial-Attacks" / "code"
    cp_file = smart / "results/baseline_seed42/checkpoints/compact_cnn_D0.pt"
    split_file = smart / "results/baseline_seed42/split.json"
    data_file = original / ".reproduction/data/pneumoniamnist_128.npz"

    for f in (cp_file, split_file, data_file, companion / "run_study.py",
              smart / "code/smart_attack.py"):
        if not f.is_file():
            raise FileNotFoundError(f"Required file missing: {f}")
    if a.out.exists() and any(a.out.iterdir()):
        raise FileExistsError(f"Output not empty (will not overwrite): {a.out}")
    a.out.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(smart / "vendor"))
    sys.path.insert(0, str(smart / "code"))
    sys.path.insert(0, str(companion))
    import run_study as study
    from smart_attack import apgd_ce_attack

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")

    checkpoint = torch.load(cp_file, map_location="cpu", weights_only=True)
    if checkpoint.get("name") != "compact_cnn":
        raise ValueError(f"Unexpected model: {checkpoint.get('name')}")
    model = study.BinaryModel(checkpoint["name"], **checkpoint["norm"]).cuda().eval()
    model.load_state_dict(checkpoint["state_dict"])

    data = study.load_data(data_file)
    images, labels = data["train"]
    labels = np.asarray(labels).reshape(-1).astype(np.int64)
    split = json.loads(split_file.read_text())
    control = np.asarray(split["control_panel_indices"], dtype=np.int64)

    # Compute eligibility on the full control panel before selecting samples.
    X = torch.from_numpy(images[control, None].astype(np.float32) / 255.0)
    y_control = labels[control]
    with torch.no_grad():
        z = np.concatenate([
            model(batch.cuda()).reshape(-1).cpu().numpy()
            for batch in X.split(32)
        ])
    eligible = ((z >= 0).astype(np.int64) == y_control)
    rng = np.random.default_rng(a.seed)
    chosen_local = []
    for cls in (0, 1):
        candidates = np.flatnonzero(eligible & (y_control == cls))
        if len(candidates) < a.per_class:
            raise ValueError(f"Class {cls}: only {len(candidates)} eligible examples")
        chosen_local.extend(rng.choice(candidates, size=a.per_class, replace=False))
    chosen_local = np.asarray(chosen_local, dtype=np.int64)
    selected_ids = control[chosen_local]

    x = X[chosen_local].cuda()
    y = torch.tensor(labels[selected_ids], dtype=torch.long, device="cuda")

    # smart_attack.py's APGD returns the original image for unsuccessful cases.
    adv = apgd_ce_attack(
        model=model, x=x, y=y, epsilon_255=a.epsilon,
        seed=a.seed, n_iter=a.steps, n_restarts=a.restarts
    )
    with torch.no_grad():
        pred_adv = (model(adv).reshape(-1) >= 0).long()
    success = (pred_adv != y).cpu().numpy()
    distances = (adv - x).abs().flatten(1).amax(dim=1).cpu().numpy() * 255
    if np.max(distances) > a.epsilon + 2e-5:
        raise AssertionError("Perturbation budget exceeded")

    rows = []
    yc = y.cpu().numpy()
    preds = pred_adv.cpu().numpy()
    for i in range(len(yc)):
        rows.append({
            "train_index": int(selected_ids[i]),
            "true_class": int(yc[i]),
            "attacked_prediction": int(preds[i]),
            "attack_success": int(success[i]),
            "linf_255": float(distances[i]),
            "epsilon_255": a.epsilon,
        })
    with (a.out / "per_image.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    rates = {
        ("normal" if cls == 0 else "pneumonia"):
            float(success[yc == cls].mean())
        for cls in (0, 1)
    }
    summary = {
        "purpose": "small control-panel smoke test, NOT final paper results",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(cp_file),
        "checkpoint_sha256": hashlib.sha256(cp_file.read_bytes()).hexdigest(),
        "data": str(data_file),
        "split": str(split_file),
        "seed": a.seed,
        "epsilon_255": a.epsilon,
        "steps": a.steps,
        "restarts": a.restarts,
        "sample_per_class": a.per_class,
        "class_asr": rates,
        "balanced_asr": float(np.mean(list(rates.values()))),
        "max_linf_255": float(np.max(distances)),
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
    }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("SUCCESS: results saved to", a.out)
    print("Normal ASR: {:.1%}".format(rates["normal"]))
    print("Pneumonia ASR: {:.1%}".format(rates["pneumonia"]))
    print("Balanced ASR: {:.1%}".format(summary["balanced_asr"]))
    print("Max pixel change (/255): {:.6f}".format(summary["max_linf_255"]))


if __name__ == "__main__":
    main()
