"""Frozen common test evaluation with per-image results and an ensemble of attacks.

Evaluates the validation-selected checkpoint of each run folder (and, once per
model and seed, its D0 baseline) on all 624 official test images. Three attacks
are run at every budget; an image counts as robust only if it is classified
correctly under all of them (worst case per image):

    apgd    APGD-CE (AutoAttack, pinned commit), --apgd-iters iterations, --apgd-restarts restarts
    pgd     margin PGD of the Original Gym (code/run_study.py), zero + random start, keeps
            the best perturbation from all iterates and from the next-lower budget
    square  Square Attack (AutoAttack), gradient-free, --square-queries queries,
            guards against gradient masking

AutoAttack's APGD-DLR is not used: it needs at least three classes and these models
output a single binary logit.

Attack seeds depend only on the budget and the image batch, so every checkpoint
faces the same random starts (paired comparisons). The official test split was
examined during earlier exploration; never tune methods or checkpoint choices on
these results.

Usage:
    python runner/evaluate.py --runs RESULTS/*/*/seed* --data DATA.npz --out RESULTS/_evaluation

With --all-sessions, every accepted checkpoint D1..Dk of each run is evaluated as
well (as in the pilot's per-session test curves). Use a separate --out folder: the
selection is already fixed by validation, and these extra results are reported
only, never used to choose a checkpoint.
Existing per-image files in --out are reused, so an interrupted evaluation resumes.
"""
from pathlib import Path
import argparse, csv, hashlib, importlib.util, json, platform, sys, time
sys.dont_write_bytecode = True
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
SEED = 20261028
ATTACKS = ("apgd", "pgd", "square")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def scores(z, y):
    pred = (np.asarray(z) >= 0).astype(int)
    r = [float(np.mean(pred[y == c] == c)) for c in (0, 1)]
    return {"balanced_accuracy": float(np.mean(r)), "accuracy": float(np.mean(pred == y)),
            "recall_normal": r[0], "recall_pneumonia": r[1], "worst_class_accuracy": min(r)}


def checkpoints_of(run):
    """Validation-selected checkpoint of a finished run, plus its D0."""
    cfg = json.loads((run / "run_config.json").read_text())
    model = cfg["model"]
    sel = json.loads((run / f"{model}_selection.json").read_text())["selected_session"]
    return cfg, model, sel


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="+", required=True, help="finished run folders (each with run_config.json and COMPLETE.json)")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--budgets", type=float, nargs="+", default=[0.5, 1.0, 2.0, 4.0], help="L-inf budgets in 1/255 units")
    ap.add_argument("--attacks", nargs="+", choices=ATTACKS, default=list(ATTACKS))
    ap.add_argument("--apgd-iters", type=int, default=100)
    ap.add_argument("--apgd-restarts", type=int, default=3)
    ap.add_argument("--pgd-steps", type=int, default=100)
    ap.add_argument("--square-queries", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--original-study", type=Path, default=REPO / "code", help="folder containing run_study.py (default: code/)")
    ap.add_argument("--all-sessions", action="store_true",
                    help="also evaluate every accepted checkpoint D1..Dk, not only the validation-selected one (report only)")
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA unavailable (pass --device cpu for testing only)")
    budgets = sorted(set(a.budgets))
    settings = {k: getattr(a, k) for k in ["attacks", "apgd_iters", "apgd_restarts", "pgd_steps", "square_queries", "batch_size"]}
    settings["budgets_255"] = budgets
    a.out.mkdir(parents=True, exist_ok=True); (a.out / "per_image").mkdir(exist_ok=True)
    proto_path = a.out / "evaluation_protocol.json"
    if proto_path.exists() and json.loads(proto_path.read_text())["settings"] != settings:
        ap.error(f"{proto_path} was written with different settings; use a new --out folder")

    study = load("original_study", a.original_study / "run_study.py")
    sys.path.insert(0, str(REPO / "smart_gym" / "code"))
    from smart_attack import apgd_ce_attack, BinaryAPGDAdapter
    import autoattack
    from autoattack.square import SquareAttack
    data = study.load_data(a.data)
    images, labels = data["test"]
    x_all = torch.from_numpy(images[:, None].astype(np.float32) / 255)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    assert len(y) == 624
    dev = a.device

    # Which checkpoints: each run's selected model, and D0 once per (model, seed).
    jobs, seen_d0 = [], set()
    for run in sorted(set(r.resolve() for r in a.runs)):
        if not (run / "COMPLETE.json").exists():
            print("skipping unfinished run", run, flush=True); continue
        cfg, model, sel = checkpoints_of(run)
        if (model, cfg["seed"]) not in seen_d0:
            seen_d0.add((model, cfg["seed"]))
            jobs.append({"label": f"baseline|{model}|seed{cfg['seed']}|D0", "arm": "baseline_D0", "model": model, "seed": cfg["seed"],
                         "session": 0, "run": str(run), "checkpoint": run / "checkpoints" / f"{model}_D0.pt"})
        sessions = [sel]
        if a.all_sessions:
            with (run / "sessions.csv").open(newline="") as f:
                sessions = sorted({int(r["session"]) for r in csv.DictReader(f) if int(r["session"]) > 0} | {sel} - {0}) or [sel]
        for s in sessions:
            jobs.append({"label": f"{cfg['arm']}|{model}|seed{cfg['seed']}|D{s}", "arm": cfg["arm"], "model": model, "seed": cfg["seed"],
                         "session": s, "run": str(run), "checkpoint": run / "checkpoints" / f"{model}_D{s}.pt"})

    timing = {}
    done_by_hash = {}            # identical checkpoints (e.g. an arm that accepted no session = its D0) are evaluated once
    for f in (a.out / "per_image").glob("*.npz"):
        done_by_hash[str(np.load(f)["checkpoint_sha256"])] = f
    for job in jobs:
        fname = a.out / "per_image" / (job["label"].replace("|", "__") + ".npz")
        if fname.exists():
            continue
        digest = sha256(job["checkpoint"])
        if digest in done_by_hash:
            d = dict(np.load(done_by_hash[digest])); d["label"] = np.array(job["label"])
            np.savez_compressed(fname, **d)
            print(f"reused {done_by_hash[digest].name} for {job['label']} (identical checkpoint)", flush=True)
            continue
        t0 = time.perf_counter()
        cp = torch.load(job["checkpoint"], map_location="cpu", weights_only=False)
        model = study.BinaryModel(job["model"], **cp["norm"]).to(dev)
        model.load_state_dict(cp["state_dict"], strict=True); model.eval().requires_grad_(False)
        with torch.no_grad():
            clean = np.concatenate([model(x_all[i:i + a.batch_size].to(dev)).reshape(-1).cpu().numpy() for i in range(0, len(y), a.batch_size)])
        adv_logits = np.zeros((len(a.attacks), len(budgets), len(y)), dtype=np.float32)
        linf = np.zeros_like(adv_logits)
        for ai, attack in enumerate(a.attacks):
            ta = time.perf_counter()
            previous = None
            for bi, b in enumerate(budgets):
                eps = b / 255; outs, advs = [], []
                for lo in range(0, len(y), a.batch_size):
                    xb = x_all[lo:lo + a.batch_size].to(dev)
                    yb = torch.as_tensor(y[lo:lo + a.batch_size], device=dev)
                    seed = SEED + 1000 * ATTACKS.index(attack) * 1000 + int(round(b * 1000)) + lo
                    if attack == "apgd":
                        adv = apgd_ce_attack(model, xb, yb, epsilon_255=b, seed=seed, n_iter=a.apgd_iters, n_restarts=a.apgd_restarts)
                    elif attack == "pgd":
                        prev = previous[lo:lo + a.batch_size].to(dev) if previous is not None else None
                        adv, _ = study.pgd(model, xb, yb.float(), eps, a.pgd_steps, seed, previous=prev)
                    else:
                        sq = SquareAttack(BinaryAPGDAdapter(model).eval(), norm="Linf", n_queries=a.square_queries, eps=eps,
                                          n_restarts=1, seed=seed, loss="margin", device=dev)
                        with torch.no_grad():
                            adv = sq.perturb(xb, yb)
                    with torch.no_grad():
                        outs.append(model(adv).reshape(-1).cpu().numpy())
                    advs.append(adv.detach().cpu())
                adv_all = torch.cat(advs)
                n = ((adv_all - x_all).abs().flatten(1).max(1).values * 255).numpy()
                assert n.max() <= b + 2e-5 and float(adv_all.min()) >= 0 and float(adv_all.max()) <= 1, f"{attack} left the budget"
                adv_logits[ai, bi] = np.concatenate(outs); linf[ai, bi] = n
                previous = adv_all
            timing.setdefault(job["label"], {})[attack] = time.perf_counter() - ta
        sign = 2 * y - 1
        idx = np.argmax(-sign[None, None] * adv_logits, axis=0)                         # strongest attack per image and budget
        worst = np.take_along_axis(adv_logits, idx[None], axis=0)[0]
        # an image already misclassified clean stays wrong: include the clean logit in the worst case
        clean_worse = (-sign * clean)[None] > (-sign[None] * worst)
        worst = np.where(clean_worse, clean[None], worst)
        np.savez_compressed(fname, labels=y, clean_logits=clean, budgets_255=np.array(budgets), attacks=np.array(a.attacks),
                            adversarial_logits=adv_logits, worst_case_logits=worst, linf_255=linf,
                            checkpoint_sha256=np.array(digest), label=np.array(job["label"]))
        done_by_hash[digest] = fname
        timing[job["label"]]["total_seconds"] = time.perf_counter() - t0
        print(f"evaluated {job['label']}  clean BA {scores(clean, y)['balanced_accuracy']:.4f}  "
              + "  ".join(f"{b:g}:{scores(worst[i], y)['balanced_accuracy']:.4f}" for i, b in enumerate(budgets)), flush=True)
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()

    # summary over every per-image file present (including earlier, resumed ones)
    rows = []
    for job in jobs:
        f = a.out / "per_image" / (job["label"].replace("|", "__") + ".npz")
        d = np.load(f)
        base = {k: job[k] for k in ["label", "arm", "model", "seed", "session", "run"]}
        rows.append({**base, "attack": "clean", "epsilon_255": 0.0, **scores(d["clean_logits"], y)})
        for bi, b in enumerate(d["budgets_255"]):
            for ai, attack in enumerate(d["attacks"]):
                rows.append({**base, "attack": str(attack), "epsilon_255": float(b), **scores(d["adversarial_logits"][ai, bi], y)})
            rows.append({**base, "attack": "worst_case", "epsilon_255": float(b), **scores(d["worst_case_logits"][bi], y)})
    with (a.out / "test_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    aa = Path(autoattack.__file__).resolve().parent
    old = json.loads(proto_path.read_text()) if proto_path.exists() else {}
    proto = {"settings": settings, "seed_base": SEED, "n_test": len(y), "dataset_sha256": sha256(a.data),
             "checkpoints": {j["label"]: {"path": str(j["checkpoint"]), "sha256": sha256(j["checkpoint"])} for j in jobs},
             "script_sha256": {"runner/evaluate.py": sha256(__file__), "code/run_study.py": sha256(REPO / "code" / "run_study.py"),
                               "smart_gym/code/smart_attack.py": sha256(REPO / "smart_gym" / "code" / "smart_attack.py"),
                               "autoattack/autopgd_base.py": sha256(aa / "autopgd_base.py"), "autoattack/square.py": sha256(aa / "square.py")},
             "checkpoint_scope": "every accepted session (report only; selection fixed by validation)" if a.all_sessions
                                 else "validation-selected checkpoint and D0",
             "robust_definition": "image robust at a budget only if correct under every attack (worst case per image, clean mistakes stay mistakes)",
             "warning": "Official test split was examined in earlier exploration; do not tune methods or checkpoint choices on these results.",
             "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                             "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"},
             "timing_seconds": {**old.get("timing_seconds", {}), **timing}}
    proto_path.write_text(json.dumps(proto, indent=2))
    print("wrote", a.out / "test_summary.csv", flush=True)


if __name__ == "__main__":
    main()
