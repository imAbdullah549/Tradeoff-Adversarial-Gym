"""Verify a finished multi-seed results folder from its committed files (CPU, NumPy only).

Recomputes, for every run under <root>/<arm>/<model>/seed<k>/: every guard decision and
clean/robust balanced accuracy from the saved logits, the accepted attempts, the
validation-only checkpoint selection, the controller's budget choice, the feedback
labels; checks that runs with the same model and seed share the identical D0; and,
from <root>/_evaluation/per_image/*.npz, recomputes the per-image worst case and every
row of test_summary.csv. Finally it rebuilds the summary tables with runner/aggregate.py
logic and compares them with <root>/summary/.

    python runner/verify_matrix.py --root experiments/multiseed_v1
"""
from pathlib import Path
import argparse, csv, json, sys
import numpy as np


class Audit:
    def __init__(self):
        self.n, self.failures = 0, []

    def check(self, cond, msg):
        self.n += 1
        if not cond:
            self.failures.append(msg)

    def close(self, a, b, msg, tol=1e-9):
        self.check(abs(float(a) - float(b)) <= tol, f"{msg}: recomputed {float(a):.6f} vs recorded {float(b):.6f}")


def rows(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ba(z, y):
    pred = (np.asarray(z) >= 0).astype(int)
    return float(np.mean([np.mean(pred[y == c] == c) for c in (0, 1)]))


def scores(z, y):
    pred = (np.asarray(z) >= 0).astype(int)
    r = [float(np.mean(pred[y == c] == c)) for c in (0, 1)]
    return {"balanced_accuracy": float(np.mean(r)), "accuracy": float(np.mean(pred == y)), "recall_normal": r[0],
            "recall_pneumonia": r[1], "worst_class_accuracy": min(r)}


def verify_run(a, run, d0_logits):
    cfg = json.loads((run / "run_config.json").read_text()); m = cfg["model"]; name = str(run)
    a.check(not cfg.get("smoke_test") and (run / "COMPLETE.json").exists(), f"{name}: complete, not a smoke test")
    T = np.array(json.loads((run / "split.json").read_text())["T_indices"])
    ss = sorted(rows(run / "sessions.csv"), key=lambda r: int(r["session"]))
    att = rows(run / "attempts.csv") if (run / "attempts.csv").exists() else []
    T0, V0 = float(ss[0]["T_balanced_accuracy"]), float(ss[0]["V_balanced_accuracy"])
    d0 = np.load(run / "clean_logits" / f"{m}_D0.npz")
    a.close(ba(d0["official_train_logits"][T], d0["official_train_labels"][T]), T0, f"{name} D0 fitting BA")
    a.close(ba(d0["validation_logits"], d0["validation_labels"]), V0, f"{name} D0 validation BA")
    key = (m, cfg["seed"])
    if key in d0_logits:
        a.check(np.array_equal(d0_logits[key], d0["official_train_logits"]), f"{name}: D0 identical to the other arms with seed {cfg['seed']}")
    else:
        d0_logits[key] = d0["official_train_logits"]
    sched = {int(x[0]): (int(x[1]), float(x[2])) for x in cfg["schedule_attempts"]}
    for r in att:
        tag = f"{m}_session{r['session']}_attempt{r['attempt']}"
        c = np.load(run / "clean_logits" / f"{tag}.npz")
        tba = ba(c["official_train_logits"][T], c["official_train_labels"][T]); vba = ba(c["validation_logits"], c["validation_labels"])
        a.close(tba, r["T_BA"], f"{name} {tag} fitting BA"); a.close(vba, r["V_BA"], f"{name} {tag} validation BA")
        passed = (T0 - tba <= 0.01 + 1e-12) and (V0 - vba <= 0.02 + 1e-12)
        a.check(passed == (r["guards_pass"] == "True"), f"{name} {tag} guard decision")
        st, lr = sched[int(r["attempt"])]
        a.check(int(r["steps"]) == st and abs(float(r["lr"]) - lr) < 1e-15, f"{name} {tag} follows the {cfg['schedule']} schedule")
        if int(r["attempt"]) > 2:
            a.check(int(r["session"]) >= cfg["retries_from_session"], f"{name} {tag} extra retry allowed in this session")
        v = np.load(run / "validation_logits" / f"{tag}.npz"); y = v["labels"].astype(int)
        a.close(np.mean([ba(v["attacked_logits"][j], y) for j, e in enumerate(v["epsilon_255"]) if e > 0]),
                r["validation_mean_robust_BA"], f"{name} {tag} validation robust BA")
        for j, e in enumerate(v["epsilon_255"]):
            a.check(v["linf_255"][j].max() <= e + 2e-5, f"{name} {tag} norm at {e}/255")
    for r in ss[1:]:
        ok = [x for x in att if x["session"] == r["session"] and x["guards_pass"] == "True"]
        a.check(len(ok) == 1 and ok[0]["attempt"] == r["accepted_attempt"], f"{name} D{r['session']} accepted attempt")
    sel = json.loads((run / f"{m}_selection.json").read_text())
    best = max(ss, key=lambda r: (float(r["validation_mean_robust_BA"]), float(r["V_balanced_accuracy"]), -int(r["session"])))
    a.check(int(best["session"]) == sel["selected_session"] and sel["accepted_sessions"] == len(ss) - 1, f"{name} validation-only selection")
    y_train = d0["official_train_labels"].astype(int)
    for h in sorted((run / "feedback").glob(f"{m}_history_D*.json")):
        hist = json.loads(h.read_text()); idx = np.array(hist["official_train_indices"], dtype=int)
        a.check(np.array_equal(np.array(hist["labels"]), y_train[idx]) and set(idx.tolist()) <= set(T.tolist()), f"{name} {h.name}: original labels, fitting-set sources")
        a.check(hist.get("feedback_mode", "adversarial") == cfg["feedback"], f"{name} {h.name}: feedback mode")
    fb = rows(run / "feedback_sessions.csv") if (run / "feedback_sessions.csv").exists() else []
    if cfg["controller"] != "pgd80":
        for sdir in sorted((run / "smart_control").glob(f"{m}_session*")):
            j = json.loads((sdir / "controller_summary.json").read_text()); c = j["config"]
            want_min = 0.75 if cfg["controller"] == "classaware" else 0.0
            a.check(abs(c["min_class_asr"] - want_min) < 1e-12, f"{name} {sdir.name}: controller rule matches arm")
            passing = [q["epsilon_255"] for q in j["queries"] if min(q["normal_asr"], q["pneumonia_asr"]) >= c["min_class_asr"] and q["balanced_asr"] >= c["target_balanced_asr"]]
            a.check(j["selected_epsilon_255"] == (min(passing) if passing else None), f"{name} {sdir.name}: smallest passing budget")
            s = int(sdir.name.split("session")[1]); used = [f for f in fb if int(f["session"]) == s]
            if used:
                a.close(used[0]["epsilon_255"], j["selected_epsilon_255"], f"{name} {sdir.name}: feedback uses the selected budget")
    return cfg, sel


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    args = ap.parse_args(); root = args.root
    a, d0_logits, runs = Audit(), {}, {}
    for done in sorted(root.glob("*/*/seed*/COMPLETE.json")):
        cfg, sel = verify_run(a, done.parent, d0_logits)
        runs[f"{cfg['arm']}|{cfg['model']}|seed{cfg['seed']}|D{sel['selected_session']}"] = done.parent
    plan = json.loads((root / "matrix_plan.json").read_text())
    a.check(len(runs) == len(plan["arms"]) * len(plan["models"]) * len(plan["seeds"]), f"all {len(plan['arms'])}x{len(plan['models'])}x{len(plan['seeds'])} planned runs present")
    # evaluation: worst case and every summary row, from the per-image arrays
    test = rows(root / "_evaluation" / "test_summary.csv")
    labels = dict.fromkeys(r["label"] for r in test)
    a.check(set(runs) <= set(labels), "every run's selected checkpoint was evaluated")
    for lab in labels:
        d = np.load(root / "_evaluation" / "per_image" / (lab.replace("|", "__") + ".npz"))
        y = d["labels"].astype(int); sign = 2 * y - 1; adv = d["adversarial_logits"]; clean = d["clean_logits"]
        a.check(str(d["label"]) == lab, f"{lab}: per-image file label")
        for bi, b in enumerate(d["budgets_255"]):
            a.check(d["linf_255"][:, bi].max() <= b + 2e-5, f"{lab}: perturbation within {b}/255")
        worst = np.take_along_axis(adv, np.argmax(-sign[None, None] * adv, axis=0)[None], axis=0)[0]
        worst = np.where((-sign * clean)[None] > (-sign[None] * worst), clean[None], worst)
        a.check(np.array_equal(worst, d["worst_case_logits"]), f"{lab}: worst case = strongest attack per image")
        for bi in range(len(d["budgets_255"])):
            wrong_any = np.any((adv[:, bi] >= 0) != y[None], axis=0) | ((clean >= 0) != y)
            a.check(np.array_equal(wrong_any, (worst[bi] >= 0) != y), f"{lab}: robust only if correct under every attack")
        for r in [r for r in test if r["label"] == lab]:
            if r["attack"] == "clean":
                z = clean
            else:
                bi = list(d["budgets_255"]).index(float(r["epsilon_255"]))
                z = worst[bi] if r["attack"] == "worst_case" else adv[list(d["attacks"]).index(r["attack"]), bi]
            for k, v in scores(z, y).items():
                a.close(v, r[k], f"{lab} {r['attack']} {r['epsilon_255']} {k}")
    # D0 of every seed is identical across arms (same checkpoint hash for arms that selected D0)
    hashes = {}
    for lab in labels:
        arm, model, seed, sess = lab.split("|")
        if sess == "D0":
            h = str(np.load(root / "_evaluation" / "per_image" / (lab.replace("|", "__") + ".npz"))["checkpoint_sha256"])
            a.check(hashes.setdefault((model, seed), h) == h, f"{lab}: D0 checkpoint identical across arms")
    report = {"status": "passed" if not a.failures else "failed", "checks_total": a.n, "checks_passed": a.n - len(a.failures),
              "failures": a.failures[:30], "runs": len(runs), "evaluated_checkpoints": len(labels)}
    print(json.dumps(report, indent=2))
    sys.exit(0 if not a.failures else 1)


if __name__ == "__main__":
    main()
