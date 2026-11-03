"""End-to-end CPU smoke test of the multi-seed pipeline on synthetic data.

Runs runner/run_matrix.py in --smoke-test mode (1 baseline epoch, tiny grids, 1 session)
for the given arms, then runner/evaluate.py and runner/aggregate.py, and checks that
every expected output exists and is internally consistent. Checks plumbing only;
the numbers are meaningless.

    python tests/smoke.py --work /tmp/smoke [--arms classaware_guard original_gym] [--seeds 42 1]
"""
from pathlib import Path
import argparse, csv, json, subprocess, sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
from equivalence import patched_study_dir   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", default=["classaware_guard", "classaware_guard_clean"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1])
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    data = a.work / "synthetic.npz"
    if not data.exists():
        subprocess.run([sys.executable, str(REPO / "tests" / "make_synthetic_data.py"), "--out", str(data)], check=True)
    study = patched_study_dir(data, a.work)
    root = a.work / "matrix"
    cmd = [sys.executable, str(REPO / "runner" / "run_matrix.py"), "--data", str(data), "--root", str(root), "--models", "compact_cnn",
           "--seeds", *map(str, a.seeds), "--arms", *a.arms, "--max-sessions", "1", "--jobs", str(a.jobs), "--device", "cpu",
           "--smoke-test", "--original-study", str(study), "--evaluate"]
    print(" ".join(cmd), flush=True)
    rc = subprocess.run(cmd).returncode
    problems = [] if rc == 0 else [f"run_matrix exit code {rc}"]
    for arm in a.arms:
        for s in a.seeds:
            run = root / arm / "compact_cnn" / f"seed{s}"
            for f in ["COMPLETE.json", "run_config.json", "sessions.csv", "compact_cnn_selection.json", "checkpoints/compact_cnn_D0.pt"]:
                if not (run / f).exists():
                    problems.append(f"missing {run.relative_to(root)}/{f}")
            if (run / "run_config.json").exists():
                cfg = json.loads((run / "run_config.json").read_text())
                if not cfg.get("smoke_test") or cfg["arm"] != arm or cfg["seed"] != s:
                    problems.append(f"{run.relative_to(root)}: run_config does not match the request")
    summary = root / "_evaluation" / "test_summary.csv"
    if summary.exists():
        with summary.open() as f:
            labels = {r["label"] for r in csv.DictReader(f)}
        expected = len(a.arms) * len(a.seeds) + len(a.seeds)           # selected checkpoints + one D0 per seed
        if len(labels) != expected:
            problems.append(f"test_summary has {len(labels)} evaluated checkpoints, expected {expected}")
    else:
        problems.append("missing _evaluation/test_summary.csv")
    for f in ["summary/per_run.csv", "summary/by_arm.csv", "summary/summary.md", "matrix_plan.json"]:
        if not (root / f).exists():
            problems.append(f"missing {f}")
    print(json.dumps({"status": "passed" if not problems else "failed", "problems": problems}, indent=2))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
