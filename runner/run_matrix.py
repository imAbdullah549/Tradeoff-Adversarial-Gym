"""Run the multi-seed experiment matrix: arms x models x seeds, then the common test.

One command runs everything, several runs in parallel on one GPU, and is safe to
interrupt: finished runs (COMPLETE.json) are skipped, unfinished ones are moved to
_incomplete/ and restarted. Results are written to --root as

    <root>/<arm>/<model>/seed<k>/      one runner/gym.py run each
    <root>/logs/                       console log of every run
    <root>/_evaluation/                runner/evaluate.py output (per-image results + test_summary.csv)
    <root>/matrix_plan.json            the exact plan, arms and software hashes

Usage on a GPU node:
    python runner/run_matrix.py --data DATA.npz --root RESULTS --jobs 4
    python runner/run_matrix.py --data DATA.npz --root RESULTS --jobs 4 --evaluate
    python runner/run_matrix.py --root RESULTS --status
"""
from pathlib import Path
import argparse, hashlib, json, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO = Path(__file__).resolve().parents[1]

# Every arm differs from its comparison partner in exactly the factor its name states.
ARMS = {
    "original_gym":           {"controller": "pgd80",      "attack": "pgd",  "schedule": "original",    "feedback": "adversarial",
                               "role": "Original Gym (Emmerich), exactly as published: reference"},
    "apgd80":                 {"controller": "apgd80",     "attack": "apgd", "schedule": "original",    "feedback": "adversarial",
                               "role": "APGD-CE attacks, plain 80% balanced controller (attack-change baseline)"},
    "classaware":             {"controller": "classaware", "attack": "apgd", "schedule": "original",    "feedback": "adversarial",
                               "role": "Smart Gym: class-aware controller (vs apgd80: effect of the class rule)"},
    "classaware_guard":       {"controller": "classaware", "attack": "apgd", "schedule": "guard_aware", "feedback": "adversarial",
                               "role": "Guard-Aware Smart Gym (vs classaware: effect of the extra retries)"},
    "classaware_small":       {"controller": "classaware", "attack": "apgd", "schedule": "small_fixed", "feedback": "adversarial",
                               "role": "fixed small updates, no retries (vs classaware_guard: retries or just smaller steps?)"},
    "classaware_guard_clean": {"controller": "classaware", "attack": "apgd", "schedule": "guard_aware", "feedback": "clean",
                               "role": "same as classaware_guard but unperturbed images (vs classaware_guard: adversarial feedback or just extra training?)"},
    "apgd80_guard":           {"controller": "apgd80",     "attack": "apgd", "schedule": "guard_aware", "feedback": "adversarial",
                               "role": "completes the 2x2 controller x schedule design (optional)"},
}
DEFAULT_ARMS = [a for a in ARMS if a != "apgd80_guard"]
MODELS = ["compact_cnn", "resnet18"]


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def runs(root, arms, models, seeds):
    return [(arm, m, s, root / arm / m / f"seed{s}") for arm in arms for m in models for s in seeds]


def launch(arm, model, seed, folder, a):
    if (folder / "COMPLETE.json").exists():
        return arm, model, seed, "already complete", 0.0
    if folder.exists():
        dest = a.root / "_incomplete" / f"{arm}_{model}_seed{seed}_{int(time.time())}"
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.move(str(folder), str(dest))
    folder.parent.mkdir(parents=True, exist_ok=True)
    spec = ARMS[arm]
    cmd = [sys.executable, "-u", str(REPO / "runner" / "gym.py"), "--model", model, "--seed", str(seed), "--arm", arm,
           "--controller", spec["controller"], "--attack", spec["attack"], "--schedule", spec["schedule"], "--feedback", spec["feedback"],
           "--max-sessions", str(a.max_sessions), "--data", str(a.data), "--out", str(folder), "--device", a.device] + \
          (["--smoke-test"] + (["--original-study", str(a.original_study)] if a.original_study else []) if a.smoke_test else [])
    log = a.root / "logs" / f"{arm}_{model}_seed{seed}.log"
    t0 = time.perf_counter()
    with log.open("w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    return arm, model, seed, "ok" if rc == 0 else f"FAILED (exit {rc}, see {log})", time.perf_counter() - t0


def status(root):
    done = sorted(p.parent for p in root.glob("*/*/seed*/COMPLETE.json"))
    started = sorted(p for p in root.glob("*/*/seed*") if p.is_dir() and not (p / "COMPLETE.json").exists())
    print(f"complete: {len(done)}   started but unfinished: {len(started)}")
    for p in done:
        c = json.loads((p / "COMPLETE.json").read_text())
        print(f"  {p.relative_to(root)}  accepted sessions {c['accepted_sessions']}  {c['seconds'] / 60:.1f} min")
    for p in started:
        print(f"  UNFINISHED {p.relative_to(root)}")
    ev = root / "_evaluation" / "test_summary.csv"
    print("evaluation:", "done" if ev.exists() else "not yet run")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="results folder (new, or an earlier one to resume)")
    ap.add_argument("--data", type=Path, help="pneumoniamnist_128.npz")
    ap.add_argument("--arms", nargs="+", choices=sorted(ARMS), default=DEFAULT_ARMS)
    ap.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4], help="42 reproduces the archived single-seed runs")
    ap.add_argument("--max-sessions", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=4, help="runs in parallel on the GPU")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--evaluate", action="store_true", help="after training, run the common test on every finished run")
    ap.add_argument("--status", action="store_true", help="only report progress")
    ap.add_argument("--smoke-test", action="store_true", help="TESTING ONLY: tiny settings to check the pipeline; results are meaningless")
    ap.add_argument("--original-study", type=Path, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.status:
        status(a.root); return
    if a.data is None:
        ap.error("--data is required")
    a.root.mkdir(parents=True, exist_ok=True); (a.root / "logs").mkdir(exist_ok=True)
    plan = {"smoke_test": a.smoke_test, "arms": {k: ARMS[k] for k in a.arms}, "models": a.models, "seeds": a.seeds, "max_sessions": a.max_sessions,
            "dataset_sha256": sha256(a.data),
            "software_sha256": {str(p.relative_to(REPO)): sha256(p) for p in [REPO / "runner" / "gym.py", REPO / "runner" / "evaluate.py",
                                                                                 REPO / "code" / "run_gym.py", REPO / "code" / "run_study.py",
                                                                                 REPO / "smart_gym" / "code" / "smart_attack.py",
                                                                                 REPO / "smart_gym" / "code" / "smart_controller.py"]}}
    sys.path.insert(0, str(REPO / "runner")); from gym import git_state
    plan["git"] = git_state()
    if plan["git"]["uncommitted_changes"]:
        print("WARNING: the code has uncommitted local changes; results will not match a GitHub commit.", flush=True)
    plan_file = a.root / "matrix_plan.json"
    if plan_file.exists():
        old = json.loads(plan_file.read_text())
        if old["software_sha256"] != plan["software_sha256"]:
            sys.exit(f"{plan_file} was written by different code. Use a new --root (results from different code must not mix).")
    plan_file.write_text(json.dumps(plan, indent=2))
    todo = runs(a.root, a.arms, a.models, a.seeds)
    print(f"{len(todo)} runs ({len(a.arms)} arms x {len(a.models)} models x {len(a.seeds)} seeds), {a.jobs} in parallel", flush=True)
    failed = 0
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        futures = [pool.submit(launch, arm, m, s, f, a) for arm, m, s, f in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            arm, m, s, msg, sec = fut.result()
            failed += msg.startswith("FAILED")
            print(f"[{i}/{len(todo)}] {arm} {m} seed{s}: {msg} ({sec / 60:.1f} min)", flush=True)
    if failed:
        sys.exit(f"{failed} run(s) failed; fix the cause and re-run the same command to resume.")
    if a.evaluate:
        done = [str(f) for *_, f in todo if (f / "COMPLETE.json").exists()]
        cmd = [sys.executable, "-u", str(REPO / "runner" / "evaluate.py"), "--runs", *done, "--data", str(a.data),
               "--out", str(a.root / "_evaluation"), "--device", a.device]
        if a.smoke_test:
            cmd += ["--budgets", "2", "--apgd-iters", "2", "--apgd-restarts", "1", "--pgd-steps", "2", "--square-queries", "10"] + \
                   (["--original-study", str(a.original_study)] if a.original_study else [])
        with (a.root / "logs" / "evaluation.log").open("w") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
        print("evaluation", "finished" if rc == 0 else f"FAILED (see {a.root / 'logs' / 'evaluation.log'})", flush=True)
        if rc == 0:
            subprocess.run([sys.executable, str(REPO / "runner" / "aggregate.py"), "--root", str(a.root)])


if __name__ == "__main__":
    main()
