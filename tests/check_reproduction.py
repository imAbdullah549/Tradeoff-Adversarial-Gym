"""Check that a new runner/gym.py run reproduces an archived run exactly (same platform).

Compares, for one model, every shared column of the result CSVs, every NPZ logit and
feedback array, and every checkpoint tensor of the new run against the archived run.

    python tests/check_reproduction.py --new RESULTS/original_gym/compact_cnn/seed42 \
        --archived .../original_gym_reproduction_seed42 --model compact_cnn

Prints "REPRODUCED EXACTLY" or the first differences. Only meaningful on the platform
and software versions of the archived run (see experiments/README.md).
"""
from pathlib import Path
import argparse, csv, json, sys
import numpy as np


def rows(p, model):
    if not p.exists():
        return None
    with open(p, newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("model", model) == model]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--archived", type=Path, required=True)
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    import torch
    problems, n = [], 0
    for name in ["sessions.csv", "attempts.csv", "validation_curves.csv", "control_queries.csv", "feedback_sessions.csv", f"{a.model}_baseline_training.csv"]:
        ra, rb = rows(a.archived / name, a.model), rows(a.new / name, a.model)
        if ra is None or rb is None:
            continue
        if len(ra) != len(rb):
            problems.append(f"{name}: {len(ra)} archived rows vs {len(rb)} new rows"); continue
        for i, (x, y) in enumerate(zip(ra, rb)):
            for k in sorted(set(x) & set(y)):
                n += 1
                if x[k] != y[k]:
                    problems.append(f"{name} row {i} {k}: archived {x[k]} vs new {y[k]}")
    for sub in ["clean_logits", "validation_logits", "control_logits", "feedback"]:
        for f in sorted((a.archived / sub).glob(f"{a.model}_*.npz")):
            g = a.new / sub / f.name
            if not g.exists():
                problems.append(f"new run lacks {sub}/{f.name}"); continue
            da, db = np.load(f), np.load(g)
            for k in sorted(set(da.files) & set(db.files)):
                if da[k].dtype.kind in "fiub":
                    n += 1
                    if not np.array_equal(da[k], db[k]):
                        problems.append(f"{sub}/{f.name}: array '{k}' differs")
    for f in sorted((a.archived / "checkpoints").glob(f"{a.model}_D*.pt")):
        g = a.new / "checkpoints" / f.name
        if not g.exists():
            problems.append(f"new run lacks checkpoints/{f.name}"); continue
        sa = torch.load(f, map_location="cpu", weights_only=False)["state_dict"]
        sb = torch.load(g, map_location="cpu", weights_only=False)["state_dict"]
        for k in sa:
            n += 1
            if not torch.equal(sa[k], sb[k]):
                problems.append(f"checkpoints/{f.name}: tensor {k} differs")
    sa = json.loads((a.archived / f"{a.model}_selection.json").read_text())
    sb = json.loads((a.new / f"{a.model}_selection.json").read_text())
    for k in ["accepted_sessions", "attempts", "selected_session"]:
        n += 1
        if sa[k] != sb[k]:
            problems.append(f"selection {k}: archived {sa[k]} vs new {sb[k]}")
    if problems:
        print(f"DIFFERENT: {len(problems)} of {n} compared values differ. First differences:")
        print("\n".join("  " + p for p in problems[:15]))
        sys.exit(1)
    print(f"REPRODUCED EXACTLY: {n} values compared, 0 differences "
          f"({sb['accepted_sessions']} accepted sessions, selected D{sb['selected_session']}).")


if __name__ == "__main__":
    main()
