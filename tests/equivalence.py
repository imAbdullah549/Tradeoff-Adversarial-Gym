"""CPU equivalence test: the unified runner reproduces the archived scripts exactly.

Runs an archived script (code/run_gym.py or a smart_gym/code script) and runner/gym.py
with matching options at seed 42 on the synthetic dataset, each in its own process,
then compares every recorded number, checkpoint and logit array. To keep CPU time
reasonable, both sides get the SAME reduced budget grids and one coaching session;
everything else (models, training, attacks, guards, seeds) is unchanged.

Usage (see tests/README.md):
    python tests/equivalence.py all --data /tmp/syn/synthetic.npz --work /tmp/equiv
"""
from pathlib import Path
import argparse, builtins, csv, functools, hashlib, importlib.util, json, shutil, subprocess, sys
import numpy as np

REPO = Path(__file__).resolve().parents[1]
GRIDS = {"CONTROLGRID": [0., 2., 8.], "VGRID": [0., 2.], "TESTGRID": [0., 2.]}
SMART_EPS = (2.0, 4.0, 8.0)
CASES = {
    # name: (archived script, archived args, runner args)
    "original": ("code/run_gym.py", [],
                 ["--controller", "pgd80", "--attack", "pgd", "--schedule", "original"]),
    "guard_aware_s1": ("smart_gym/code/run_gym_guard_aware_resnet_session1.py",
                       ["--models", "compact_cnn", "--guard-aware-retries", "--apgd-steps", "5", "--later-feedback-steps", "5", "--skip-final-test"],
                       ["--controller", "classaware", "--attack", "apgd", "--schedule", "guard_aware", "--apgd-steps", "5"]),
}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def patched_study_dir(data, work):
    """Copy of code/run_study.py whose dataset MD5 check accepts the synthetic file."""
    d = work / "study"; d.mkdir(parents=True, exist_ok=True)
    src = (REPO / "code" / "run_study.py").read_text()
    md5 = hashlib.md5(Path(data).read_bytes()).hexdigest()
    import re
    src = re.sub(r'EXPECTED_MD5\s*=\s*"[0-9a-f]+"', f'EXPECTED_MD5 = "{md5}"', src)
    (d / "run_study.py").write_text(src)
    return d


def shrink_smart_controller():
    sys.path.insert(0, str(REPO / "smart_gym" / "code"))
    import smart_controller
    if not isinstance(smart_controller.ControllerConfig, functools.partial):
        smart_controller.ControllerConfig = functools.partial(smart_controller.ControllerConfig, epsilons_255=SMART_EPS)
    return smart_controller


def run_archived(case, data, out, study_dir):
    import torch
    script, extra, _ = CASES[case]
    real = torch.cuda.is_available                    # archived mains assert a GPU once; answer True only to that check
    def first_call_true():
        torch.cuda.is_available = real
        return True
    torch.cuda.is_available = first_call_true
    torch.cuda.get_device_name = lambda *a: "cpu (equivalence test)"
    mod = load("archived", REPO / script)
    for k, v in GRIDS.items():
        setattr(mod, k, list(v))
    mod.NAMES = ["compact_cnn"] if case == "original" else mod.NAMES
    if case == "original":                            # one coaching session: range(1,6) -> range(1,2)
        mod.range = lambda *a: builtins.range(1, 2) if a == (1, 6) else builtins.range(*a)
    init = mod.Runner.__init__
    def cpu_init(self, *a, **k):
        init(self, *a, **k); self.device = "cpu"
    mod.Runner.__init__ = cpu_init
    if "ControllerConfig" in vars(mod):
        sc = shrink_smart_controller(); mod.ControllerConfig = sc.ControllerConfig
    if case == "original":                            # archived original also runs a final test; skip it like the runner
        mod.Runner.final_test = lambda self, *a, **k: None
    sys.argv = [script, "--original-study", str(study_dir), "--data", str(data), "--out", str(out), "--scratch", str(out / "scratch")] + \
               (["--max-sessions", "1"] if case != "original" else []) + extra
    mod.main()


def run_new(case, data, out, study_dir):
    sys.path.insert(0, str(REPO / "runner"))
    import gym
    for k, v in GRIDS.items():
        setattr(gym.rg, k, list(v))
    if CASES[case][2][1] != "pgd80":
        shrink_smart_controller()
    gym.main(["--model", "compact_cnn", "--seed", "42", "--max-sessions", "1", "--device", "cpu", "--original-study", str(study_dir),
              "--data", str(data), "--out", str(out), "--arm", f"equivalence_{case}"] + CASES[case][2])


def rows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def compare(a, b):
    """Every shared column of every shared CSV, every checkpoint tensor and every NPZ array must match exactly."""
    problems, n = [], 0
    for name in ["sessions.csv", "attempts.csv", "validation_curves.csv", "control_queries.csv", "feedback_sessions.csv", "compact_cnn_baseline_training.csv"]:
        ra, rb = rows(a / name), rows(b / name)
        if len(ra) != len(rb):
            problems.append(f"{name}: {len(ra)} vs {len(rb)} rows"); continue
        for i, (x, y) in enumerate(zip(ra, rb)):
            for k in sorted(set(x) & set(y)):
                n += 1
                if x[k] != y[k]:
                    problems.append(f"{name} row {i} {k}: {x[k]} vs {y[k]}")
    for sub in ["clean_logits", "validation_logits", "control_logits", "feedback"]:
        for f in sorted((a / sub).glob("*.npz")):
            g = b / sub / f.name
            if not g.exists():
                problems.append(f"missing {sub}/{f.name}"); continue
            da, db = np.load(f), np.load(g)
            for k in set(da.files) & set(db.files):
                n += 1
                if da[k].dtype.kind in "fiub" and not np.array_equal(da[k], db[k]):
                    problems.append(f"{sub}/{f.name}:{k} differs")
    import torch
    for f in sorted((a / "checkpoints").glob("*.pt")):
        sa = torch.load(f, map_location="cpu", weights_only=False)["state_dict"]
        sb = torch.load(b / "checkpoints" / f.name, map_location="cpu", weights_only=False)["state_dict"]
        for k in sa:
            n += 1
            if not torch.equal(sa[k], sb[k]):
                problems.append(f"checkpoint {f.name}:{k} differs")
    sel_a = json.loads(next(a.glob("*_selection.json")).read_text()); sel_b = json.loads(next(b.glob("*_selection.json")).read_text())
    for k in ["accepted_sessions", "attempts", "selected_session"]:
        n += 1
        if sel_a[k] != sel_b[k]:
            problems.append(f"selection {k}: {sel_a[k]} vs {sel_b[k]}")
    return n, problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["all", "archived", "new", "compare"])
    ap.add_argument("--case", choices=sorted(CASES))
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    a = ap.parse_args()
    study_dir = patched_study_dir(a.data, a.work)
    if a.mode == "archived":
        run_archived(a.case, a.data, a.work / a.case / "archived", study_dir); return
    if a.mode == "new":
        run_new(a.case, a.data, a.work / a.case / "runner", study_dir); return
    cases = [a.case] if a.case else sorted(CASES)
    report = {}
    for case in cases:
        if a.mode == "all":
            for side in ["archived", "new"]:
                d = a.work / case / ("archived" if side == "archived" else "runner")
                if (d / ("COMPLETE.json")).exists() or (d / "trajectories_frozen_before_test.json").exists():
                    continue
                shutil.rmtree(d, ignore_errors=True)
                subprocess.run([sys.executable, __file__, side, "--case", case, "--data", str(a.data), "--work", str(a.work)], check=True)
        n, problems = compare(a.work / case / "archived", a.work / case / "runner")
        report[case] = {"values_compared": n, "differences": problems[:20], "identical": not problems}
    print(json.dumps(report, indent=2))
    sys.exit(0 if all(r["identical"] for r in report.values()) else 1)


if __name__ == "__main__":
    main()
