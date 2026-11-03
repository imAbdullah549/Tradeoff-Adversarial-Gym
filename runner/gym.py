"""Unified Adversarial Gym runner: one model, one training seed, one experimental arm per call.

Built on the Original Gym (code/run_gym.py), which is imported unchanged; this file
only overrides the parts that vary between experimental arms. Every factor is an
explicit option, so arms differ in exactly the factors they name:

    --controller   pgd80          Original Gym: PGD-20, smallest budget with >=80% balanced attack success
                   apgd80         APGD-CE, same >=80% balanced rule, no per-class minimum, no selective retry
                   classaware     Smart Gym: APGD-CE, >=75% per class and >=80% balanced, one selective retry
    --attack       pgd | apgd     attack used for feedback generation AND validation curves
    --schedule     original       defender updates: 40 steps @1e-4, retry 20 @5e-5
                   guard_aware    original + 10 @2.5e-5 + 5 @1e-5 (from --retries-from, default session 1)
                   small_fixed    a single 10-step update @2.5e-5, no retry
    --feedback     adversarial    successful attacks with original labels (the Gym)
                   clean          the same selected source images, unperturbed (step-matched clean control)

Training seed: --seed changes model initialisation, data order, dropout, attack starts and
update sampling. The data split (fitting/control/validation) is the Original Gym's fixed
split for every seed, so all seeds and arms share identical evaluation cohorts. With
--seed 42 every random stream equals the archived scripts' streams, so the archived runs
are reproduced exactly on the same platform (see runner/README.md, "Equivalence").

The official test set is never read here; use runner/evaluate.py after training.
"""
from pathlib import Path
import argparse, copy, hashlib, importlib.util, json, platform, sys, time
sys.dont_write_bytecode = True
import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]
SEED_STRIDE = 100_000_000          # separates the random streams of different training seeds
ARCHIVED = REPO / "smart_gym" / "code"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rg = _load("original_gym", REPO / "code" / "run_gym.py")     # Original Gym, unchanged
SCHEDULES = {
    "original": [(1, 40, 1e-4), (2, 20, 5e-5)],
    "guard_aware": [(1, 40, 1e-4), (2, 20, 5e-5), (3, 10, 2.5e-5), (4, 5, 1e-5)],
    "small_fixed": [(1, 10, 2.5e-5)],
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_state():
    """Commit of this repository and whether tracked files differ from it (None outside a git checkout)."""
    import subprocess
    try:
        commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        # code folders only; untracked files count too, so uncommitted new code is never reported as a clean commit
        dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "runner", "code", "smart_gym/code", "tests"],
                                    capture_output=True, text=True).stdout.strip())
        return {"commit": commit, "uncommitted_changes": dirty}
    except Exception:
        return {"commit": None, "uncommitted_changes": None}


class GymRunner(rg.Runner):
    def __init__(self, args, study):
        super().__init__(args, study)
        self.device = args.device
        self.off = 0 if args.seed == 42 else args.seed * SEED_STRIDE
        self.timing = {}
        if args.controller != "pgd80" or args.attack == "apgd":
            sys.path.insert(0, str(ARCHIVED))
            import smart_attack, smart_controller
            self.apgd, self.ctrl = smart_attack.apgd_ce_attack, smart_controller

    # ---- attacks -------------------------------------------------------------------------------
    def attack(self, model, x, y, budget, seed, kind, previous=None):
        if self.a.attack == "pgd":
            return rg.Runner.attack(self, model, x, y, budget, seed, kind, previous)
        return self.apgd_attack(model, x, y, budget, seed, kind)

    def apgd_attack(self, model, x, y, budget, seed, kind):
        """Fresh APGD-CE from the clean image (identical to smart_gym/code/run_gym_smart.py)."""
        if budget == 0:
            return x.clone(), self.predict(model, x), np.zeros(len(y))
        model.eval(); model.requires_grad_(False)
        advs, zs = [], []
        for lo in range(0, len(y), 32):
            hi = min(lo + 32, len(y))
            chunk = x[lo:hi].to(self.device)
            yy = torch.tensor(y[lo:hi], dtype=torch.long, device=self.device)
            adv = self.apgd(model, chunk, yy, epsilon_255=float(budget), seed=seed + lo, n_iter=self.a.apgd_steps, n_restarts=1)
            with torch.no_grad():
                z = model(adv).reshape(-1)
            advs.append(adv.detach().cpu()); zs.append(z.detach().cpu().numpy())
        adv = torch.cat(advs); z = np.concatenate(zs)
        norm = (adv - x).abs().flatten(1).max(1).values.numpy().astype(np.float64) * 255
        assert norm.max() <= budget + 2e-5 and float(adv.min()) >= 0 and float(adv.max()) <= 1
        self.cost[f"{kind}_gradient_image_evaluations"] += len(y) * self.a.apgd_steps
        return adv, z, norm

    def curve(self, model, x, y, grid, seed, kind, name, session, tag, fixed_correct=None):
        rows, rmean, correct = rg.Runner.curve(self, model, x, y, grid, seed, kind, name, session, tag, fixed_correct)
        if self.a.attack == "apgd":
            for r in rows:
                r["gradient_image_evaluations"] = 0 if r["epsilon_255"] == 0 else len(y) * self.a.apgd_steps
        return rows, rmean, correct

    # ---- budget controllers ----------------------------------------------------------------------
    def control(self, model, x, y, name, session):
        if self.a.controller == "pgd80":
            return self.control_pgd80(model, x, y, name, session)
        return self.control_apgd(model, x, y, name, session)

    def control_pgd80(self, model, x, y, name, session):
        """Original Gym controller (code/run_gym.py), always with PGD, seeds offset per training seed."""
        cz = self.predict(model, x); eligible = (cz >= 0) == y
        assert all((eligible & (y == c)).sum() >= 16 for c in [0, 1]), "Insufficient control eligibility"
        archive = {}; rows = []

        def query(b, phase, num):
            lower = sorted(z for z in archive if z < b); prev = archive[lower[-1]]["adv"] if lower else None
            adv, z, norm = rg.Runner.attack(self, model, x, y, b, 1000000 + session * 100000 + num * 10000 + self.off, "control", prev)
            wrong = (z >= 0) != y; q = float(np.mean([wrong[eligible & (y == c)].mean() for c in [0, 1]]))
            row = {"model": name, "session": session, "query": num, "phase": phase, "epsilon_255": b, "balanced_asr": q,
                   "eligible_normal": int((eligible & (y == 0)).sum()), "eligible_pneumonia": int((eligible & (y == 1)).sum()),
                   "success_normal": int(wrong[eligible & (y == 0)].sum()), "success_pneumonia": int(wrong[eligible & (y == 1)].sum()),
                   "max_linf_255": float(norm.max()), "gradient_image_evaluations": 0 if b == 0 else len(y) * 40}
            rows.append(row); archive[b] = {"adv": adv, "z": z, "norm": norm, "q": q}
            sign = 2 * y - 1
            for h in [k for k in archive if k > b]:
                old = archive[h]; improve = -sign * z > -sign * old["z"]
                old["adv"][improve] = adv[improve]; old["z"][improve] = z[improve]; old["norm"][improve] = norm[improve]
                w = (old["z"] >= 0) != y; old["q"] = float(np.mean([w[eligible & (y == c)].mean() for c in [0, 1]]))
            return q

        for i, b in enumerate(rg.CONTROLGRID):
            query(b, "coarse", i)
        if not [b for b in archive if archive[b]["q"] >= .8]:
            self.controlrows.extend(rows); self.flush(); return None
        for i in range(3):
            hi = min(b for b in archive if archive[b]["q"] >= .8); lo = max(b for b in archive if b < hi and archive[b]["q"] < .8)
            query((lo + hi) / 2, "midpoint", len(rg.CONTROLGRID) + i)
        chosen = min(b for b in archive if archive[b]["q"] >= .8)
        for r in rows:
            r["final_archive_balanced_asr"] = archive[r["epsilon_255"]]["q"]
        self.controlrows.extend(rows)
        ordered = sorted(archive)
        np.savez_compressed(self.out / "control_logits" / f"{name}_session{session}.npz", labels=y, clean_logits=cz, eligible=eligible,
                            budgets_255=np.array(ordered), attacked_logits=np.stack([archive[b]["z"] for b in ordered]),
                            linf_255=np.stack([archive[b]["norm"] for b in ordered]))
        return chosen, archive[chosen]["q"], eligible

    def control_apgd(self, model, x, y, name, session):
        """Smart Gym controller (smart_gym/code/smart_controller.py); apgd80 removes the class rule and the retry."""
        model.eval(); model.requires_grad_(False)
        seed = 42 + session * 100000 + rg.NAMES.index(name) * 1000000 + self.off
        if self.a.controller == "classaware":
            cfg = self.ctrl.ControllerConfig(seed=seed)
        else:
            cfg = self.ctrl.ControllerConfig(seed=seed, min_class_asr=0.0, max_attempts_per_epsilon=1)
        report = self.ctrl.ClassAwareAPGDController(cfg).select_budget(model, x, y, output_dir=self.out / "smart_control" / f"{name}_session{session}")
        self.cost["control_gradient_image_evaluations"] += report["gradient_image_evaluations"]
        for i, q in enumerate(report["queries"]):
            self.controlrows.append({"model": name, "session": session, "query": i, "phase": "smart_apgd" if self.a.controller == "classaware" else "apgd80",
                                     "epsilon_255": q["epsilon_255"], "balanced_asr": q["balanced_asr"], "normal_asr": q["normal_asr"],
                                     "pneumonia_asr": q["pneumonia_asr"], "passing": q["passing"],
                                     "eligible_normal": q["eligible_normal"], "eligible_pneumonia": q["eligible_pneumonia"],
                                     "success_normal": q["success_normal"], "success_pneumonia": q["success_pneumonia"],
                                     "gradient_image_evaluations": sum(a["attacked_images"] * a["steps"] for a in q["attempts"])})
        self.flush()
        epsilon = report["selected_epsilon_255"]
        if epsilon is None:
            return None
        z = self.predict(model, x)
        return float(epsilon), float(report["selected_balanced_asr"]), (z >= 0) == y

    # ---- baseline training (seeded) ----------------------------------------------------------------
    def train_baseline(self, name, ti, ty, vi, vy, norm):
        s = self.a.seed
        self.s.seed_all(s); model = self.s.BinaryModel(name, **norm).to(self.device)
        ds = torch.utils.data.TensorDataset(ti, torch.tensor(ty, dtype=torch.float32))
        dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(s))
        count = np.bincount(ty); criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(count[0] / count[1], device=self.device))
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 10)
        best = (-1., -1.); hist = []
        for epoch in range(1, self.a.baseline_epochs + 1):
            model.train(); model.requires_grad_(True); total = 0
            for x, y in dl:
                opt.zero_grad(set_to_none=True); loss = criterion(model(x.to(self.device)), y.to(self.device)); loss.backward(); opt.step()
                total += float(loss.detach()) * len(y)
                self.cost["baseline_training_examples"] += len(y); self.cost["baseline_optimizer_steps"] += 1
            m = rg.metric(self.predict(model, vi), vy); key = (m["balanced_accuracy"], m["auroc"])
            hist.append({"epoch": epoch, "loss": total / len(ti), "validation_balanced_accuracy": m["balanced_accuracy"], "validation_auroc": m["auroc"]})
            if key > best:
                best = key
                torch.save({"name": name, "state_dict": model.state_dict(), "norm": norm, "epoch": epoch, "validation_metrics": m, "seed": s},
                           self.out / "checkpoints" / f"{name}_D0.pt")
            sched.step(); print(name, "baseline epoch", epoch, "VBA", round(key[0], 4), flush=True)
        rg.write_csv(self.out / f"{name}_baseline_training.csv", hist)
        cp = torch.load(self.out / "checkpoints" / f"{name}_D0.pt", map_location=self.device, weights_only=False)
        model.load_state_dict(cp["state_dict"])
        return model

    # ---- the Gym loop ------------------------------------------------------------------------------
    def run_model(self, name, data, T, P, C, V, norm, priorities):
        a, off, t0 = self.a, self.off, time.perf_counter()
        images, yy = data["train"]; yy = yy.astype(np.int64)
        ti = torch.from_numpy(images[T, None].astype(np.float32) / 255); ty = yy[T]
        vi = torch.from_numpy(data["val"][0][V, None].astype(np.float32) / 255); vy = data["val"][1][V].astype(np.int64)
        ci = torch.from_numpy(images[C, None].astype(np.float32) / 255); cy = yy[C]
        model = self.train_baseline(name, ti, ty, vi, vy, norm)
        self.timing["baseline_seconds"] = time.perf_counter() - t0
        base, train_z, vz = self.clean_metrics(model, data, T, P, V, f"{name}_D0")
        vrows, rmean, baseline_vcorrect = self.curve(model, vi, vy, rg.VGRID, 2000000 + off, "validation", name, 0, f"{name}_D0")
        self.valcurves.extend(vrows); self.save_session(name, 0, base, rmean, 0, 0)
        print(name, "BASELINE", json.dumps({"TBA": base["T"]["balanced_accuracy"], "VBA": base["V"]["balanced_accuracy"], "Rmean": rmean}), flush=True)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        history = {"x": torch.empty((0, 1, 128, 128)), "y": np.array([], dtype=np.int64), "source": np.array([], dtype=np.int64), "session": np.array([], dtype=np.int64)}
        cap = 20 if a.schedule == "guard_aware" else 10
        accepted = 0; total_attempts = 0; reason = f"{a.max_sessions} requested coaching sessions processed"
        self.timing["sessions"] = []
        for session in range(1, a.max_sessions + 1):
            ts = time.perf_counter()
            controlled = self.control(model, ci, cy, name, session)
            if controlled is None:
                reason = "no evaluated control policy reached the attack-success target"; break
            epsilon, controlq, eligibility = controlled
            train_z = self.predict(model, torch.from_numpy(images[:, None].astype(np.float32) / 255))
            pool = []
            for c in [0, 1]:
                eligible = [i for i in priorities[str(c)] if (train_z[i] >= 0) == bool(c)]
                if len(eligible) < 256:
                    raise RuntimeError("Insufficient clean-correct fitting feedback pool")
                pool.extend(eligible[:256])
            pool = np.array(pool); fy = yy[pool]; fx = torch.from_numpy(images[pool, None].astype(np.float32) / 255)
            assert np.all((train_z[pool] >= 0) == fy) and set(pool).issubset(set(T))
            adv, az, anorm = self.attack(model, fx, fy, epsilon, 3000000 + session * 100000 + off, "feedback")
            success = (az >= 0) != fy
            if not all((success & (fy == c)).any() for c in [0, 1]):
                reason = "feedback has no successful example in one class"; break
            shown = adv[success] if a.feedback == "adversarial" else fx[success]
            current = {"x": shown, "y": fy[success], "source": pool[success], "session": np.full(success.sum(), session, dtype=np.int64)}
            assert np.array_equal(current["y"], yy[current["source"]])
            np.savez_compressed(self.out / "feedback" / f"{name}_session{session}.npz", attacked=adv[success].numpy(), shown_to_defender=np.array(a.feedback),
                                labels=current["y"], official_train_indices=current["source"], original_clean_uint8=images[current["source"], None],
                                clean_predictions=(train_z[current["source"]] >= 0).astype(np.int64), attacked_predictions=(az[success] >= 0).astype(np.int64),
                                feedback_session=current["session"], pool_indices=pool, pool_labels=fy, pool_clean_logits=train_z[pool],
                                pool_attacked_logits=az, pool_success=success, pool_linf_255=anorm, epsilon_255=np.array(epsilon))
            self.feedbackrows.append({"model": name, "session": session, "epsilon_255": epsilon, "control_BASR": controlq,
                                      "control_eligible_normal": int((eligibility & (cy == 0)).sum()), "control_eligible_pneumonia": int((eligibility & (cy == 1)).sum()),
                                      "pool_n": 512, "feedback_mode": a.feedback, "successful_normal": int((success & (fy == 0)).sum()),
                                      "successful_pneumonia": int((success & (fy == 1)).sum()), "history_before": len(history["y"]), "max_linf_255": float(anorm.max()),
                                      "accepted_feedback": False, "new_feedback_count": int(success.sum()), "cumulative_coach_examples_after": len(history["y"]),
                                      "augmented_training_examples_after": len(T) + len(history["y"]), "unique_coach_source_ids_after": int(len(np.unique(history["source"])))})
            model_before = copy.deepcopy(model.state_dict()); opt_before = copy.deepcopy(opt.state_dict())
            schedule = [s for s in SCHEDULES[a.schedule] if s[0] <= 2 or session >= a.retries_from]
            accepted_this = False
            for attempt, steps, lr in schedule:
                if total_attempts >= cap:
                    break
                if attempt > 1:          # every retry restarts from the last accepted model and optimizer
                    model.load_state_dict(model_before); opt.load_state_dict(opt_before)
                total_attempts += 1; tag = f"{name}_session{session}_attempt{attempt}"
                loss = self.gym_update(model, opt, ti, ty, current, history, steps, lr, 42000 + rg.NAMES.index(name) * 1000 + session * 10 + attempt + off)
                m, _, _ = self.clean_metrics(model, data, T, P, V, tag)
                rows, rmean, _ = self.curve(model, vi, vy, rg.VGRID, 2000000 + off, "validation", name, session, tag, baseline_vcorrect)
                tdrop = base["T"]["balanced_accuracy"] - m["T"]["balanced_accuracy"]
                vdrop = base["V"]["balanced_accuracy"] - m["V"]["balanced_accuracy"]
                passes = tdrop <= .01 + 1e-12 and vdrop <= .02 + 1e-12
                self.attempts.append({"model": name, "session": session, "attempt": attempt, "steps": steps, "lr": lr, "loss": loss,
                                      "T_BA": m["T"]["balanced_accuracy"], "V_BA": m["V"]["balanced_accuracy"],
                                      "T_BA_drop_vs_baseline": tdrop, "V_BA_drop_vs_baseline": vdrop, "validation_mean_robust_BA": rmean,
                                      "guards_pass": passes, "control_epsilon_255": epsilon, "training_examples": steps * 64, "training_optimizer_steps": steps})
                self.flush()
                print(name, "SESSION", session, "attempt", attempt, "eps", epsilon, "TBA", round(m["T"]["balanced_accuracy"], 4),
                      "VBA", round(m["V"]["balanced_accuracy"], 4), "Rmean", round(rmean, 4), "guards", passes, flush=True)
                if passes:
                    accepted += 1; accepted_this = True
                    torch.save({"name": name, "state_dict": model.state_dict(), "norm": norm, "session": accepted, "seed": a.seed, "accepted_attempt": attempt,
                                "clean_metrics": m, "Rmean": rmean}, self.out / "checkpoints" / f"{name}_D{accepted}.pt")
                    for r in rows:
                        r["tag"] = f"{name}_D{accepted}"
                    self.valcurves.extend(rows); self.save_session(name, accepted, m, rmean, epsilon, attempt)
                    for key in history:
                        history[key] = torch.cat([history[key], current[key]]) if key == "x" else np.concatenate([history[key], current[key]])
                    self.feedbackrows[-1].update({"accepted_feedback": True, "cumulative_coach_examples_after": len(history["y"]),
                                                  "augmented_training_examples_after": len(T) + len(history["y"]),
                                                  "unique_coach_source_ids_after": int(len(np.unique(history["source"])))})
                    rg.write_json(self.out / "feedback" / f"{name}_history_D{accepted}.json",
                                  {"official_train_indices": history["source"].tolist(), "feedback_session": history["session"].tolist(),
                                   "labels": history["y"].tolist(), "n": len(history["y"]), "augmented_training_examples": len(T) + len(history["y"]),
                                   "feedback_mode": a.feedback})
                    self.flush(); break
            self.timing["sessions"].append({"session": session, "seconds": time.perf_counter() - ts, "accepted": accepted_this})
            if not accepted_this:
                model.load_state_dict(model_before); opt.load_state_dict(opt_before)
                reason = "clean-performance guard failed all allowed defender-update attempts"; break
        choices = [r for r in self.sessions if r["model"] == name]
        chosen = max(choices, key=lambda r: (r["validation_mean_robust_BA"], r["V_balanced_accuracy"], -r["session"]))
        rg.write_json(self.out / f"{name}_selection.json", {"accepted_sessions": accepted, "attempts": total_attempts, "stop_reason": reason,
                                                             "selected_session": chosen["session"],
                                                             "selection": "maximum mean full-validation robust BA over the nonzero validation grid; ties clean validation BA, then earlier; D0 included",
                                                             "baseline_metrics": base})
        self.timing["model_seconds"] = time.perf_counter() - t0
        return accepted


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=rg.NAMES, required=True)
    ap.add_argument("--seed", type=int, required=True, help="training seed (42 reproduces the archived runs)")
    ap.add_argument("--controller", choices=["pgd80", "apgd80", "classaware"], required=True)
    ap.add_argument("--attack", choices=["pgd", "apgd"], required=True, help="attack for feedback and validation")
    ap.add_argument("--schedule", choices=sorted(SCHEDULES), required=True)
    ap.add_argument("--feedback", choices=["adversarial", "clean"], default="adversarial")
    ap.add_argument("--retries-from", type=int, default=1, help="first session allowing guard_aware attempts 3-4 (archived CNN run used 2)")
    ap.add_argument("--max-sessions", type=int, default=5)
    ap.add_argument("--apgd-steps", type=int, default=40)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="new or empty folder")
    ap.add_argument("--arm", default="custom", help="label recorded in run_config.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--original-study", type=Path, default=REPO / "code", help="folder containing run_study.py (default: code/)")
    ap.add_argument("--smoke-test", action="store_true",
                    help="TESTING ONLY: 1 baseline epoch, tiny budget grids, 2 APGD steps. Checks the pipeline end to end; results are meaningless")
    a = ap.parse_args(argv)
    if a.seed < 0 or not 1 <= a.max_sessions <= 5 or a.apgd_steps < 1 or a.retries_from < 1:
        ap.error("invalid --seed, --max-sessions, --apgd-steps or --retries-from")
    if a.out.exists() and any(a.out.iterdir()):
        ap.error(f"output folder must be new or empty: {a.out}")
    if a.device == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA unavailable; run on a GPU node (or pass --device cpu for testing only)")
    a.baseline_epochs = 10
    if a.smoke_test:
        a.baseline_epochs, a.apgd_steps = 1, 2
        rg.CONTROLGRID, rg.VGRID = [0., 2., 8.], [0., 2.]
        sys.path.insert(0, str(ARCHIVED)); import functools, smart_controller
        smart_controller.ControllerConfig = functools.partial(smart_controller.ControllerConfig, epsilons_255=(2.0, 4.0, 8.0), initial_steps=2, retry_steps=2)
    a.out.mkdir(parents=True, exist_ok=True); a.scratch = a.out
    for d in ["checkpoints", "clean_logits", "validation_logits", "control_logits", "feedback"]:
        (a.out / d).mkdir(exist_ok=True)
    study = _load("original_study", a.original_study / "run_study.py")
    torch.set_num_threads(4); study.seed_all(42)
    data = study.load_data(a.data)
    T, P, C, V, norm, priorities = rg.prep_split(data, a.out)
    hashes = {"runner/gym.py": sha256(__file__), "code/run_gym.py": sha256(REPO / "code" / "run_gym.py"),
              "run_study.py": sha256(a.original_study / "run_study.py"), "dataset": sha256(a.data)}
    if a.controller != "pgd80" or a.attack == "apgd":
        hashes.update({f"smart_gym/code/{f}": sha256(ARCHIVED / f) for f in ["smart_attack.py", "smart_controller.py"]})
        import autoattack
        aa = Path(autoattack.__file__).resolve().parent
        hashes["autoattack/autopgd_base.py"] = sha256(aa / "autopgd_base.py")
    config = {"arm": a.arm, "model": a.model, "seed": a.seed, "controller": a.controller, "attack": a.attack, "schedule": a.schedule,
              "schedule_attempts": SCHEDULES[a.schedule], "retries_from_session": a.retries_from, "feedback": a.feedback,
              "max_sessions": a.max_sessions, "apgd_steps": a.apgd_steps, "seed_stride": SEED_STRIDE,
              "smoke_test": a.smoke_test, "baseline_epochs": a.baseline_epochs,
              "split": "Original Gym fixed split (code/run_gym.py prep_split, split seed 42) for every training seed",
              "guards": "fitting BA drop <= 1 point and validation BA drop <= 2 points, both versus D0",
              "test_set": "never read during training", "script_sha256": hashes, "git": git_state(), "command": sys.argv,
              "environment": {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
                              "numpy": np.__version__, "device": a.device,
                              "gpu": torch.cuda.get_device_name(0) if a.device == "cuda" else "cpu"}}
    rg.write_json(a.out / "run_config.json", config)
    runner = GymRunner(a, study)
    start = time.perf_counter()
    accepted = runner.run_model(a.model, data, T, P, C, V, norm, priorities)
    runner.flush()
    config["timing"] = {**runner.timing, "total_seconds": time.perf_counter() - start,
                        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated() if a.device == "cuda" else None}
    rg.write_json(a.out / "run_config.json", config)
    rg.write_json(a.out / "COMPLETE.json", {"status": "complete", "accepted_sessions": accepted, "seconds": time.perf_counter() - start})


if __name__ == "__main__":
    main()
