"""Publication figures for a finished multi-seed results folder.

Reads <root>/summary/per_run.csv and <root>/_evaluation/ and writes PNG (300 dpi)
and SVG files to <root>/figures/:

    gym_in_action           progress per session (validation) and final strong test, three key arms;
                            also gym_in_action_paper.pdf (LNCS text width, no title) for the manuscript
    robustness_by_arm       robust test BA per arm, every seed as a dot, mean ± SD
    tradeoff                clean vs robust test BA per arm (mean ± SD)
    paired_effects          planned paired comparisons: mean difference, 95% bootstrap, every seed
    budget_curves           worst-case robust BA over the perturbation budget
    classwise_2             Normal vs Pneumonia robust accuracy at 2/255

Colour encodes the role of an arm (no Gym training, Gym without retries, gentle
updates, clean-image control), never its rank; every arm is also named on an
axis, so identity never depends on colour alone. Deterministic: same input, same
image (fixed bootstrap seed, no timestamps in SVG metadata).

    python runner/plot_matrix.py --root experiments/multiseed_v1
"""
from pathlib import Path
import argparse, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
ROLE = {"none": ("#8c8b86", "No Gym training"), "gym": ("#2a78d6", "Gym, original updates"),
        "gentle": ("#eb6834", "Gym, gentle updates"), "control": ("#1baf7a", "Clean-image control")}
ARMS = [  # (key, label, role) in display order, top to bottom
    ("baseline_D0", "No Gym training (D0)", "none"),
    ("original_gym", "Original Gym (PGD)", "gym"),
    ("apgd80", "APGD", "gym"),
    ("classaware", "APGD + Smart", "gym"),
    ("classaware_small", "APGD + Smart + small steps", "gentle"),
    ("apgd80_guard", "APGD + Guard-Aware", "gentle"),
    ("classaware_guard", "APGD + Smart + Guard-Aware", "gentle"),
    ("classaware_guard_clean", "Guard-Aware on clean images", "control"),
]
MODELS = [("compact_cnn", "Compact CNN"), ("resnet18", "ResNet-18")]
COMPARISONS = [  # (arm, versus, label)
    ("apgd80", "original_gym", "APGD vs PGD"),
    ("classaware", "apgd80", "Smart class rule"),
    ("apgd80_guard", "apgd80", "Guard-Aware retries (APGD)"),
    ("classaware_guard", "classaware", "Guard-Aware retries (Smart)"),
    ("classaware_small", "classaware", "Fixed small steps (Smart)"),
    ("classaware_guard", "classaware_small", "Retries vs fixed small steps"),
    ("classaware_guard", "classaware_guard_clean", "Adversarial vs clean feedback"),
]


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlesize": 10,
                         "axes.titleweight": "bold", "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                         "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "gym", "svg.fonttype": "none",
                         "pdf.fonttype": 42, "ps.fonttype": 42})


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def load(root):
    with open(root / "summary" / "per_run.csv", newline="") as f:
        runs = list(csv.DictReader(f))
    for r in runs:
        r["seed"] = int(r["seed"])
        for k in list(r):
            if k not in ("arm", "model", "seed", "stop_reason"):
                try:
                    r[k] = float(r[k])
                except (TypeError, ValueError):
                    r[k] = np.nan
    return runs


def values(runs, arm, model, key):
    return {r["seed"]: r[key] for r in runs if r["arm"] == arm and r["model"] == model and r.get(key) == r.get(key)}


def bootstrap(d, rng, n=10000):
    m = rng.choice(np.asarray(d), size=(n, len(d)), replace=True).mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def robustness_by_arm(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    for ax, (model, title) in zip(axes, MODELS):
        for i, (arm, label, role) in enumerate(ARMS):
            v = np.array(list(values(runs, arm, model, "robust_test_BA").values())) * 100
            if not len(v):
                continue
            y = len(ARMS) - 1 - i; color = ROLE[role][0]
            ax.errorbar(v.mean(), y, xerr=v.std(ddof=1), fmt="none", ecolor=color, elinewidth=2, capsize=0, zorder=2)
            ax.scatter(v, np.full(len(v), y) + np.linspace(-.18, .18, len(v)), s=14, color=color, alpha=.55, linewidths=0, zorder=3)
            ax.scatter(v.mean(), y, s=46, color=color, edgecolors=SURFACE, linewidths=1.5, zorder=4)
            ax.text(v.mean(), y + .32, f"{v.mean():.1f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.set_title(title); ax.set_xlabel("Robust test balanced accuracy (%)")
        ax.grid(axis="x", color=GRID, linewidth=.8); ax.set_axisbelow(True)
        ax.set_yticks(range(len(ARMS))); ax.set_yticklabels([a[1] for a in ARMS][::-1])
        ax.set_ylim(-.6, len(ARMS) - .3)
    fig.suptitle("Robustness after Gym training: 5 seeds per arm (dots), mean ± SD", fontsize=10, color=INK, x=.55)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=l) for c, l in ROLE.values()]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.55, -.06), fontsize=8)
    fig.text(.55, -.1, "Robust = correct under all of APGD-CE (3 restarts), margin PGD and Square; mean over budgets 0.5, 1, 2, 4 /255; 624 test images.",
             ha="center", fontsize=7, color=INK2)
    save(fig, out, "robustness_by_arm")


def place_labels(ax, pts, fs=7.5):
    """Greedy, deterministic placement of short labels next to points without overlap."""
    fig = ax.figure; fig.canvas.draw(); k = fig.dpi / 72
    xy = [ax.transData.transform(p) for p, _ in pts]
    cand = [(7, 5), (7, -11), (-13, 5), (-13, -11), (-3, 9), (-3, -16), (9, -3), (-16, -3)]
    cand += [(2 * dx, 2 * dy) for dx, dy in cand]
    boxes, w, h = [], 9 * k, 9 * k
    for i, ((p, text), (x, y)) in enumerate(zip(pts, xy)):
        for dx, dy in cand:
            bx, by = x + dx * k, y + dy * k
            box = (bx - 1, by - 1, bx + w + len(text) * 0, by + h)
            clash = any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]) for b in boxes)
            clash |= any(j != i and box[0] - 5 * k < px < box[2] + 5 * k and box[1] - 5 * k < py < box[3] + 5 * k
                         for j, (px, py) in enumerate(xy))
            if not clash:
                break
        boxes.append(box)
        far = abs(dx) > 10 or abs(dy) > 12
        ax.annotate(text, p, xytext=(dx, dy), textcoords="offset points", fontsize=fs, fontweight="bold", color=INK,
                    va="bottom", ha="left", zorder=6, bbox=dict(facecolor=SURFACE, edgecolor="none", pad=.4, alpha=.9),
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=.6) if far else None)


def tradeoff(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    for ax, (model, title) in zip(axes, MODELS):
        pts = []
        for n, (arm, label, role) in enumerate(ARMS, 1):
            c = np.array(list(values(runs, arm, model, "clean_test_BA").values())) * 100
            r = np.array(list(values(runs, arm, model, "robust_test_BA").values())) * 100
            if not len(c):
                continue
            color = ROLE[role][0]
            ax.errorbar(c.mean(), r.mean(), xerr=c.std(ddof=1), yerr=r.std(ddof=1), fmt="none", ecolor=color,
                        elinewidth=1, alpha=.45, capsize=0, zorder=2)
            ax.scatter(c.mean(), r.mean(), s=40, color=color, edgecolors=SURFACE, linewidths=1.2, zorder=4)
            pts.append(((c.mean(), r.mean()), str(n)))
        ax.set_title(title); ax.set_xlabel("Clean test BA (%)"); ax.set_ylabel("Robust test BA (%)")
        ax.grid(color=GRID, linewidth=.8); ax.set_axisbelow(True)
        ax.margins(.12)
        place_labels(ax, pts)
    fig.suptitle("Clean accuracy vs robustness (mean ± SD over 5 seeds; up = more robust)", fontsize=10)
    fig.tight_layout(rect=(0, .2, 1, 1))
    key = [f"{n}  {label}" for n, (_, label, _) in enumerate(ARMS, 1)]
    for col in range(2):
        fig.text(.1 + col * .45, .17, "\n".join(key[col * 4:(col + 1) * 4]), fontsize=7.5, color=INK, va="top", linespacing=1.5)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=l) for c, l in ROLE.values()]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, -.04), fontsize=7.5)
    save(fig, out, "tradeoff")


def paired_effects(runs, out):
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.2), sharey=True)
    for col, (model, title) in enumerate(MODELS):
        for row, (key, xlabel) in enumerate([("robust_test_BA", "Δ robust test BA (pp)"), ("clean_test_BA", "Δ clean test BA (pp)")]):
            ax = axes[row, col]
            for i, (x, y, label) in enumerate(COMPARISONS):
                a, b = values(runs, x, model, key), values(runs, y, model, key)
                d = np.array([a[s] - b[s] for s in sorted(set(a) & set(b))]) * 100
                if not len(d):
                    continue
                yy = len(COMPARISONS) - 1 - i
                lo, hi = bootstrap(d, rng)
                color = ROLE["gentle"][0] if "Guard" in label or "small" in label or "Retries" in label else \
                        ROLE["control"][0] if "clean" in label else ROLE["gym"][0]
                ax.plot([lo, hi], [yy, yy], color=color, lw=2.2, solid_capstyle="round", zorder=2)
                ax.scatter(d, np.full(len(d), yy) + np.linspace(-.17, .17, len(d)), s=11, color=color, alpha=.5, linewidths=0, zorder=3)
                ax.scatter(d.mean(), yy, s=40, color=color, edgecolors=SURFACE, linewidths=1.4, zorder=4)
                ax.text(d.mean(), yy + .27, f"{d.mean():+.1f} · {int((d > 0).sum())}/{len(d)} higher", ha="center", va="bottom",
                        fontsize=6.3, color=INK2, zorder=5, bbox=dict(facecolor=SURFACE, edgecolor="none", pad=.6, alpha=.9))
            ax.axvline(0, color=INK2, lw=.9, zorder=1)
            ax.grid(axis="x", color=GRID, linewidth=.8); ax.set_axisbelow(True)
            ax.set_yticks(range(len(COMPARISONS))); ax.set_yticklabels([c[2] for c in COMPARISONS][::-1], fontsize=7.5)
            ax.set_ylim(-.6, len(COMPARISONS) - .2)
            lo_x, hi_x = ax.get_xlim(); pad = .06 * (hi_x - lo_x); ax.set_xlim(lo_x - pad, hi_x + pad)
            ax.set_xlabel(xlabel, fontsize=8)
            if row == 0:
                ax.set_title(title)
    fig.suptitle("Paired effects (same seed = same starting model): mean, 95% bootstrap interval, every seed", fontsize=9.5)
    fig.tight_layout()
    save(fig, out, "paired_effects")


def budget_curves(root, runs, out):
    show = ["baseline_D0", "original_gym", "classaware", "classaware_small", "classaware_guard", "classaware_guard_clean"]
    marker = {"baseline_D0": "o", "original_gym": "o", "classaware": "s", "classaware_small": "s", "classaware_guard": "D", "classaware_guard_clean": "^"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    for ax, (model, title) in zip(axes, MODELS):
        for arm in show:
            label, role = [(l, r) for k, l, r in ARMS if k == arm][0]
            curves = []
            for f in sorted((root / "_evaluation" / "per_image").glob(f"{arm}__{model}__seed*__D*.npz")):
                d = np.load(f); y = d["labels"].astype(int)
                clean = np.mean([np.mean(((d["clean_logits"] >= 0).astype(int))[y == c] == c) for c in (0, 1)])
                rob = [np.mean([np.mean(((w >= 0).astype(int))[y == c] == c) for c in (0, 1)]) for w in d["worst_case_logits"]]
                curves.append([clean] + rob); budgets = [0.] + list(d["budgets_255"])
            if not curves:
                continue
            c = np.array(curves) * 100; color = ROLE[role][0]
            ax.plot(budgets, c.mean(0), color=color, lw=2, marker=marker[arm], ms=4.5, mec=SURFACE, mew=1, label=label,
                    ls="--" if role == "control" else "-")
            ax.fill_between(budgets, c.mean(0) - c.std(0, ddof=1), c.mean(0) + c.std(0, ddof=1), color=color, alpha=.12, linewidth=0)
        ax.set_title(title); ax.set_xlabel("Perturbation budget ε (×1/255)"); ax.set_xticks(budgets)
        ax.grid(color=GRID, linewidth=.8); ax.set_axisbelow(True)
    axes[0].set_ylabel("Test balanced accuracy (%)")
    axes[1].legend(fontsize=6.8, frameon=False, loc="upper right")
    fig.suptitle("Accuracy under the strongest of three attacks (mean ± SD over 5 seeds)", fontsize=10)
    fig.tight_layout()
    save(fig, out, "budget_curves")


def classwise(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    normal_c, pneu_c = ROLE["gym"][0], ROLE["gentle"][0]
    for ax, (model, title) in zip(axes, MODELS):
        for i, (arm, label, role) in enumerate(ARMS):
            n = np.array(list(values(runs, arm, model, "normal_robust_2").values())) * 100
            p = np.array(list(values(runs, arm, model, "pneumonia_robust_2").values())) * 100
            if not len(n):
                continue
            y = len(ARMS) - 1 - i
            ax.plot([n.mean(), p.mean()], [y, y], color=GRID, lw=3, zorder=1, solid_capstyle="round")
            ax.scatter(n.mean(), y, s=42, color=normal_c, edgecolors=SURFACE, linewidths=1.3, zorder=3, label="Normal" if i == 0 else None)
            ax.scatter(p.mean(), y, s=42, color=pneu_c, marker="D", edgecolors=SURFACE, linewidths=1.3, zorder=3, label="Pneumonia" if i == 0 else None)
        ax.set_title(title); ax.set_xlabel("Robust accuracy at ε = 2/255 (%)")
        ax.grid(axis="x", color=GRID, linewidth=.8); ax.set_axisbelow(True)
        ax.set_yticks(range(len(ARMS))); ax.set_yticklabels([a[1] for a in ARMS][::-1])
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Robustness by class (mean over 5 seeds): gains concentrate in the Pneumonia class", fontsize=10, x=.55)
    fig.tight_layout()
    save(fig, out, "classwise_2")


def gym_in_action(root, runs, out, paper=False):
    """Session-by-session progress (validation) with the final common test (test) at the right.

    paper=True: LNCS text width (no title, compact size, vector PDF) for the manuscript."""
    show = [("original_gym", "Original Gym (PGD)", ROLE["gym"][0], "-", "o", True),
            ("classaware_small", "APGD + Smart + small steps", ROLE["gentle"][0], "--", "s", False),
            ("apgd80_guard", "APGD + Guard-Aware", ROLE["gentle"][0], "-", "D", True)]
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 4.7) if paper else (7.2, 5.2), sharex="col", gridspec_kw={"height_ratios": [1.7, 1]})
    xt = 7.0
    for j, (model, title) in enumerate(MODELS):
        top, bot = axes[0, j], axes[1, j]
        for k, (arm, label, color, ls, mk, band) in enumerate(show):
            traj, eps = [], [[] for _ in range(6)]
            for d in sorted((root / arm / model).glob("seed*")):
                with open(d / "sessions.csv", newline="") as f:
                    rows = {int(r["session"]): r for r in csv.DictReader(f)}
                last, tr = None, []
                for s in range(6):
                    last = rows.get(s, last)
                    tr.append(100 * float(last["validation_mean_robust_BA"]))
                    if s in rows and s > 0:
                        eps[s].append(float(rows[s]["selected_control_epsilon_255"]))
                traj.append(tr)
            traj = np.array(traj); mu, sd = traj.mean(0), traj.std(0, ddof=1); x = np.arange(6)
            if band:
                top.fill_between(x, mu - sd, mu + sd, color=color, alpha=.12, lw=0, zorder=1)
            top.plot(x, mu, ls=ls, color=color, lw=2, marker=mk, ms=5, mec=SURFACE, mew=1, zorder=3)
            test = np.array(list(values(runs, arm, model, "robust_test_BA").values())) * 100
            xk = xt + (k - 1) * .75
            top.errorbar(xk, test.mean(), yerr=test.std(ddof=1), fmt=mk, ms=5.5, color=color, mec=SURFACE, mew=1,
                         elinewidth=1.4, capsize=0, zorder=4)
            top.text(xk + .12, test.mean(), f"{test.mean():.1f}", fontsize=6 if paper else 6.5, color=INK, ha="left", va="center", zorder=5,
                     bbox=dict(facecolor=SURFACE, edgecolor="none", pad=.2, alpha=.85))
            es = [s for s in range(1, 6) if eps[s]]
            bot.plot(es, [np.mean(eps[s]) for s in es], ls=ls, color=color, lw=2, marker=mk, ms=5, mec=SURFACE, mew=1)
        base = np.array(list(values(runs, "baseline_D0", model, "robust_test_BA").values())) * 100
        top.axhline(base.mean(), xmin=0, xmax=1, color=ROLE["none"][0], lw=1, ls=":", zorder=2)
        top.text(-.25, base.mean() + .4, f"untrained D0 on the test: {base.mean():.1f}", fontsize=6.8, color=INK2, va="bottom")
        top.axvline(5.8, color=INK2, lw=.8, ls=":")
        top.set_title(title, pad=16); top.grid(axis="y", color=GRID, lw=.8); bot.grid(axis="y", color=GRID, lw=.8)
        top.set_axisbelow(True); bot.set_axisbelow(True)
        bot.set_xticks(list(range(6)) + [xt]); bot.set_xticklabels(["D0", "1", "2", "3", "4", "5", "final\ntest"])
        bot.set_xlim(-.4, xt + 1.35); bot.set_ylim(0, 5.6); bot.set_xlabel("Gym session")
        top.text(2.5, 1.0, "during training (validation)" if paper else "during training: validation, Gym's own attack", transform=top.get_xaxis_transform(),
                 ha="center", va="bottom", fontsize=7, color=INK2)
        top.text(xt + .2, 1.0, "test" if paper else "strong test", transform=top.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color=INK2)
    axes[0, 0].set_ylabel("Robust BA (%)" if paper else "Robust balanced accuracy (%)")
    axes[1, 0].set_ylabel("Budget ε (×1/255)" if paper else "Attack strength chosen\n(ε × 1/255)")
    if not paper:
        fig.suptitle("The Gym in action: the original Gym stops after one session, Guard-Aware keeps learning (5 seeds, mean ± SD)", fontsize=9.5, y=1.0)
    handles = [plt.Line2D([], [], color=c, ls=ls, marker=mk, lw=2, mec=SURFACE, label=l) for _, l, c, ls, mk, _ in show]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.05), fontsize=7 if paper else 8)
    fig.tight_layout(rect=(0, .02, 1, 1 if paper else .97))
    if paper:
        fig.savefig(out / "gym_in_action_paper.pdf", bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)
    else:
        save(fig, out, "gym_in_action")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: <root>/figures)")
    a = ap.parse_args()
    style(); runs = load(a.root)
    out = a.out or a.root / "figures"; out.mkdir(parents=True, exist_ok=True)
    gym_in_action(a.root, runs, out); gym_in_action(a.root, runs, out, paper=True); robustness_by_arm(runs, out); tradeoff(runs, out); paired_effects(runs, out); budget_curves(a.root, runs, out); classwise(runs, out)
    print("wrote", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
