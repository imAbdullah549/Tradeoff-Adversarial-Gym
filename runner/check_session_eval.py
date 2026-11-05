"""Check a per-session test evaluation (runner/evaluate.py --all-sessions) against its files
and against the frozen evaluation of the same study. CPU, NumPy only.

1. Every row of <sessions>/test_summary.csv is recomputed from the per-image files.
2. Checkpoints evaluated in both folders (D0 and the selected checkpoints) have identical
   checkpoint hashes, identical clean predictions, and worst-case decisions that differ on at
   most --max-flip-rate of image-budget pairs (GPU attacks on ResNet-18 are not bitwise
   repeatable; on multiseed_v1 one decision in 49,920 differs).

Usage:
    python runner/check_session_eval.py --root experiments/multiseed_v1
"""
from pathlib import Path
import argparse, csv, json, sys
import numpy as np


def scores(z, y):
    pred = (np.asarray(z) >= 0).astype(int)
    r = [float(np.mean(pred[y == c] == c)) for c in (0, 1)]
    return {"balanced_accuracy": float(np.mean(r)), "accuracy": float(np.mean(pred == y)),
            "recall_normal": r[0], "recall_pneumonia": r[1], "worst_class_accuracy": min(r)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--sessions", default="_evaluation_sessions")
    ap.add_argument("--frozen", default="_evaluation")
    ap.add_argument("--max-flip-rate", type=float, default=1e-3)
    a = ap.parse_args()
    S, F = a.root / a.sessions, a.root / a.frozen
    problems, checks = [], 0

    # 1. summary rows from per-image files
    with (S / "test_summary.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    cache = {}
    for r in rows:
        lab = r["label"]
        if lab not in cache:
            cache[lab] = np.load(S / "per_image" / (lab.replace("|", "__") + ".npz"))
        d = cache[lab]; y = d["labels"]
        if r["attack"] == "clean":
            z = d["clean_logits"]
        else:
            bi = [float(b) for b in d["budgets_255"]].index(float(r["epsilon_255"]))
            z = d["worst_case_logits"][bi] if r["attack"] == "worst_case" else \
                d["adversarial_logits"][[str(x) for x in d["attacks"]].index(r["attack"]), bi]
        for k, v in scores(z, y).items():
            checks += 1
            if abs(float(r[k]) - v) > 1e-12:
                problems.append(f"{lab} {r['attack']} {r['epsilon_255']} {k}: {r[k]} != {v}")

    # 2. agreement with the frozen evaluation
    ps = json.loads((S / "evaluation_protocol.json").read_text())
    pf = json.loads((F / "evaluation_protocol.json").read_text())
    if ps["settings"] != pf["settings"]:
        problems.append("attack settings differ from the frozen evaluation")
    flips = pairs = shared = 0
    for lab, info in ps["checkpoints"].items():
        if lab not in pf["checkpoints"]:
            continue
        shared += 1; checks += 3
        if info["sha256"] != pf["checkpoints"][lab]["sha256"]:
            problems.append(f"{lab}: checkpoint hash differs")
        f = lab.replace("|", "__") + ".npz"
        s, z = np.load(S / "per_image" / f), np.load(F / "per_image" / f)
        if not np.array_equal(s["clean_logits"] >= 0, z["clean_logits"] >= 0):
            problems.append(f"{lab}: clean predictions differ")
        flips += int(np.sum((s["worst_case_logits"] >= 0) != (z["worst_case_logits"] >= 0)))
        pairs += s["worst_case_logits"].size
    rate = flips / max(pairs, 1)
    if rate > a.max_flip_rate:
        problems.append(f"worst-case decisions differ on {flips}/{pairs} image-budget pairs")
    sessions = sorted({(r["arm"], r["model"], r["seed"], int(r["session"])) for r in rows})
    print(json.dumps({"status": "passed" if not problems else "failed", "checks": checks,
                      "checkpoints": len(ps["checkpoints"]), "shared_with_frozen": shared,
                      "worst_case_decisions_differing": f"{flips}/{pairs}", "sessions": len(sessions),
                      "problems": problems[:20]}, indent=2))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
