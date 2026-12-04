"""Per-session learning trajectory of one run, in the design of the pilot figure.

Same layout, markers, colours and style as `code/plot_gym.py` (gym_learning_trajectories):
top, clean balanced accuracy on the unchanged fitting, validation and test sets; bottom,
mean robust BA on validation (the Gym's own attack) and test (worst case of APGD-CE,
margin PGD and Square, from `runner/evaluate.py --all-sessions`), over {0.5, 1, 2, 4}/255.
Dotted lines: the fitting (D0 - 1 point) and validation (D0 - 2 points) guard floors.

Usage:
    python runner/plot_trajectory.py --root experiments/multiseed_v1 --arm apgd80_guard --seed 42
Writes <root>/figures/trajectory_<arm>_seed<seed>.{png,svg,pdf} (deterministic).
"""
from pathlib import Path
import argparse, csv, sys
sys.dont_write_bytecode = True
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = [("compact_cnn", "Compact CNN"), ("resnet18", "ResNet-18")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--arm", default="apgd80_guard")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sessions-eval", type=Path, default=None, help="default: <root>/_evaluation_sessions")
    ap.add_argument("--out", type=Path, default=None, help="default: <root>/figures")
    a = ap.parse_args()
    ev = a.sessions_eval or a.root / "_evaluation_sessions"
    out = a.out or a.root / "figures"; out.mkdir(parents=True, exist_ok=True)
    with (ev / "test_summary.csv").open(newline="") as f:
        tests = list(csv.DictReader(f))

    def test(model, session, kind):
        arm = "baseline_D0" if session == 0 else a.arm
        rows = [r for r in tests if r["arm"] == arm and r["model"] == model and int(r["seed"]) == a.seed
                and int(r["session"]) == session and r["attack"] == kind]
        if kind == "clean":
            assert len(rows) == 1, (model, session); return 100 * float(rows[0]["balanced_accuracy"])
        assert len(rows) == 4, (model, session); return 100 * sum(float(r["balanced_accuracy"]) for r in rows) / 4

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
                         "svg.hashsalt": "adversarial-gym",
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(6.1, 5.0), sharex="col", constrained_layout=True)
    max_session = 0
    for col, (model, title) in enumerate(MODELS):
        with (a.root / a.arm / model / f"seed{a.seed}" / "sessions.csv").open(newline="") as f:
            rows = sorted(csv.DictReader(f), key=lambda r: int(r["session"]))
        s = [int(r["session"]) for r in rows]; max_session = max(max_session, max(s))
        top, bot = axes[:, col]
        top.plot(s, [100 * float(r["T_balanced_accuracy"]) for r in rows], "o-", lw=.9, ms=3.1, color="#1a6f86", label="Original fitting data")
        top.plot(s, [100 * float(r["V_balanced_accuracy"]) for r in rows], "s-", lw=.9, ms=3.1, color="#9a5e25", label="Validation")
        top.plot(s, [test(model, k, "clean") for k in s], "^-", lw=.9, ms=3.1, color="#805a99", label="Test")
        top.axhline(100 * float(rows[0]["T_balanced_accuracy"]) - 1, color="#1a6f86", linestyle=":", linewidth=.9)   # fitting guard floor
        top.axhline(100 * float(rows[0]["V_balanced_accuracy"]) - 2, color="#9a5e25", linestyle=":", linewidth=.9)   # validation guard floor
        top.set_title(title); top.grid(alpha=.2); top.legend(fontsize=7.2, frameon=False)
        bot.plot(s, [100 * float(r["validation_mean_robust_BA"]) for r in rows], "s-", lw=.9, ms=3.1, color="#9a5e25", label="Validation")
        bot.plot(s, [test(model, k, "worst_case") for k in s], "^-", lw=.9, ms=3.1, color="#805a99", label="Test")
        bot.grid(alpha=.2); bot.legend(fontsize=8, frameon=False)
    for ax in axes[1]:
        ax.set(xlabel="Accepted Gym session", xticks=list(range(max_session + 1)), xlim=(-.15, max_session + .15))
    axes[0, 0].set_ylabel("Clean balanced accuracy (%)")
    axes[1, 0].set_ylabel("Mean robust BA (%)")
    name = f"trajectory_{a.arm}_seed{a.seed}"
    fig.savefig(out / f"{name}.png", dpi=300, metadata={"Software": None})
    fig.savefig(out / f"{name}.svg", metadata={"Date": None})
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print("wrote", out / f"{name}.png")


if __name__ == "__main__":
    main()
