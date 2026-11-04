"""Summarise a finished experiment matrix across seeds, with paired comparisons.

Reads <root>/<arm>/<model>/seed<k>/ (training) and <root>/_evaluation/test_summary.csv
(common test) and writes <root>/summary/:

    per_run.csv            one row per run: sessions, optimizer steps, time, test metrics
    by_arm.csv             mean and standard deviation over seeds, per arm and model
    paired_differences.csv planned comparisons, paired by seed (same seed = same D0)
    summary.md             the same tables, readable

Robust balanced accuracy is the per-image worst case over all evaluation attacks,
averaged over the evaluated budgets. Paired differences report the mean over seeds,
a 95% percentile-bootstrap interval over seeds and how many seeds favour each side.
With five seeds these intervals are coarse; they describe consistency, not
significance.
"""
from pathlib import Path
import argparse, csv, json
import numpy as np

COMPARISONS = [
    ("apgd80", "original_gym", "PGD -> APGD-CE attacks (plain 80% controller)"),
    ("classaware", "apgd80", "class-aware controller rule"),
    ("classaware_guard", "classaware", "extra cautious retries"),
    ("classaware_guard", "classaware_small", "retries vs fixed small steps"),
    ("classaware_guard", "classaware_guard_clean", "adversarial vs clean feedback (same steps)"),
    ("apgd80_guard", "apgd80", "extra retries with the plain controller"),
    ("classaware_guard", "apgd80_guard", "class-aware rule with retries"),
    ("classaware_small", "classaware", "fixed small steps"),
]
METRICS = [("accepted_sessions", "Accepted sessions"), ("accepted_optimizer_steps", "Accepted optimizer steps"),
           ("clean_test_BA", "Clean test BA"), ("robust_test_BA", "Robust test BA (mean)"),
           ("worst_class_robust_2", "Worst-class robust acc. at 2/255"),
           ("normal_robust_2", "Normal robust acc. at 2/255"), ("pneumonia_robust_2", "Pneumonia robust acc. at 2/255"),
           ("run_minutes", "Run time (min)")]


def rows(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def bootstrap(d, rng, n=10000):
    d = np.asarray(d, float)
    if len(d) < 2:
        return float("nan"), float("nan")
    means = rng.choice(d, size=(n, len(d)), replace=True).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    a = ap.parse_args()
    test = rows(a.root / "_evaluation" / "test_summary.csv") if (a.root / "_evaluation" / "test_summary.csv").exists() else []
    per_run = []
    for done in sorted(a.root.glob("*/*/seed*/COMPLETE.json")):
        run = done.parent
        cfg = json.loads((run / "run_config.json").read_text()); m = cfg["model"]
        sel = json.loads((run / f"{m}_selection.json").read_text())
        att = rows(run / "attempts.csv") if (run / "attempts.csv").exists() else []
        r = {"arm": cfg["arm"], "model": m, "seed": cfg["seed"], "accepted_sessions": sel["accepted_sessions"],
             "selected_session": sel["selected_session"], "attempts": sel["attempts"], "stop_reason": sel["stop_reason"],
             "accepted_optimizer_steps": sum(int(x["training_optimizer_steps"]) for x in att if x["guards_pass"] == "True"),
             "total_optimizer_steps": sum(int(x["training_optimizer_steps"]) for x in att),
             "run_minutes": cfg.get("timing", {}).get("total_seconds", float("nan")) / 60}
        label = f"{cfg['arm']}|{m}|seed{cfg['seed']}|D{sel['selected_session']}"
        t = [x for x in test if x["label"] == label]
        if t:
            worst = [x for x in t if x["attack"] == "worst_case"]
            at2 = [x for x in worst if float(x["epsilon_255"]) == 2.0]
            r.update({"clean_test_BA": float([x for x in t if x["attack"] == "clean"][0]["balanced_accuracy"]),
                      "robust_test_BA": float(np.mean([float(x["balanced_accuracy"]) for x in worst])),
                      **({"worst_class_robust_2": float(at2[0]["worst_class_accuracy"]), "normal_robust_2": float(at2[0]["recall_normal"]),
                          "pneumonia_robust_2": float(at2[0]["recall_pneumonia"])} if at2 else {})})
        per_run.append(r)
    baseline = {}
    for x in test:
        if x["arm"] == "baseline_D0":
            key = (x["model"], int(x["seed"]))
            b = baseline.setdefault(key, {"arm": "baseline_D0", "model": x["model"], "seed": int(x["seed"]), "accepted_sessions": 0,
                                          "accepted_optimizer_steps": 0, "_worst": []})
            if x["attack"] == "clean":
                b["clean_test_BA"] = float(x["balanced_accuracy"])
            elif x["attack"] == "worst_case":
                b["_worst"].append(float(x["balanced_accuracy"]))
                if float(x["epsilon_255"]) == 2.0:
                    b.update({"worst_class_robust_2": float(x["worst_class_accuracy"]), "normal_robust_2": float(x["recall_normal"]),
                              "pneumonia_robust_2": float(x["recall_pneumonia"])})
    for b in baseline.values():
        b["robust_test_BA"] = float(np.mean(b.pop("_worst")))
        per_run.append(b)
    out = a.root / "summary"; out.mkdir(exist_ok=True)
    keys = sorted({k for r in per_run for k in r}, key=lambda k: (k not in ("arm", "model", "seed"), k))
    with (out / "per_run.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(per_run)

    by_arm = []
    for arm in dict.fromkeys(r["arm"] for r in per_run):
        for m in dict.fromkeys(r["model"] for r in per_run):
            sub = [r for r in per_run if r["arm"] == arm and r["model"] == m]
            if not sub:
                continue
            row = {"arm": arm, "model": m, "n_seeds": len(sub)}
            for k, _ in METRICS:
                v = [r[k] for r in sub if k in r and r[k] == r[k]]
                row[f"{k}_mean"] = float(np.mean(v)) if v else ""
                row[f"{k}_sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else ""
            by_arm.append(row)
    with (out / "by_arm.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(by_arm[0])); w.writeheader(); w.writerows(by_arm)

    rng = np.random.default_rng(0)
    paired = []
    comps = COMPARISONS + [(arm, "baseline_D0", "Gym training vs untrained D0") for arm in dict.fromkeys(r["arm"] for r in per_run) if arm != "baseline_D0"]
    for x, y, what in comps:
        for m in dict.fromkeys(r["model"] for r in per_run):
            ax = {r["seed"]: r for r in per_run if r["arm"] == x and r["model"] == m}
            ay = {r["seed"]: r for r in per_run if r["arm"] == y and r["model"] == m}
            seeds = sorted(set(ax) & set(ay))
            if not seeds:
                continue
            for k, name in METRICS:
                d = [ax[s][k] - ay[s][k] for s in seeds if k in ax[s] and k in ay[s] and ax[s][k] == ax[s][k] and ay[s][k] == ay[s][k]]
                if not d:
                    continue
                lo, hi = bootstrap(d, rng)
                paired.append({"comparison": what, "arm": x, "versus": y, "model": m, "metric": k, "n_seeds": len(d),
                               "mean_difference": float(np.mean(d)), "ci95_low": lo, "ci95_high": hi,
                               "seeds_arm_higher": int(sum(v > 0 for v in d)), "seeds_equal": int(sum(v == 0 for v in d)),
                               "seeds_arm_lower": int(sum(v < 0 for v in d))})
    if paired:
        with (out / "paired_differences.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(paired[0])); w.writeheader(); w.writerows(paired)

    def fmt(v, k):
        if v == "" or v != v:
            return "–"
        return f"{100 * v:.2f}" if k.endswith("BA") or "robust" in k else f"{v:.2f}"
    md = ["# Multi-seed summary", "", f"Results folder: `{a.root}`. Mean ± SD over seeds; BA and accuracies in %. "
          "Robust = per-image worst case over all evaluation attacks.", ""]
    for m in dict.fromkeys(r["model"] for r in by_arm):
        md += [f"## {m}", "", "| Arm | n | " + " | ".join(n for _, n in METRICS) + " |", "|---|---:|" + "---:|" * len(METRICS)]
        for r in [r for r in by_arm if r["model"] == m]:
            md.append(f"| {r['arm']} | {r['n_seeds']} | " + " | ".join(
                f"{fmt(r[k + '_mean'], k)} ± {fmt(r[k + '_sd'], k)}" if r[k + "_sd"] != "" else fmt(r[k + "_mean"], k) for k, _ in METRICS) + " |")
        md.append("")
    if paired:
        md += ["## Paired comparisons (robust test BA and clean test BA)", "",
               "| Model | Comparison | Arm − versus | Metric | Mean diff (pp) | 95% bootstrap | Seeds higher / equal / lower |", "|---|---|---|---|---:|---|---|"]
        for p in paired:
            if p["metric"] in ("robust_test_BA", "clean_test_BA", "worst_class_robust_2"):
                md.append(f"| {p['model']} | {p['comparison']} | {p['arm']} − {p['versus']} | {p['metric']} | {100 * p['mean_difference']:+.2f} | "
                          f"[{100 * p['ci95_low']:+.2f}, {100 * p['ci95_high']:+.2f}] | {p['seeds_arm_higher']} / {p['seeds_equal']} / {p['seeds_arm_lower']} |")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
