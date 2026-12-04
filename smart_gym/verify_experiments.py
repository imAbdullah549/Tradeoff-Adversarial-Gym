"""Verify the CSC Roihu Smart / Guard-Aware Gym experiments from committed evidence.

CPU only, NumPy only. Recomputes every recorded guard decision, clean and robust
balanced accuracy, accepted attempt, checkpoint selection, controller budget
choice, feedback-label provenance and common-test summary from the raw
CSV/JSON/NPZ files in experiments/, and checks that each run's recorded script
hash matches the code committed in this repository.

With --artifacts it additionally checks the large files from the GitHub Release
(checkpoints and feedback tensors) against experiments/ARTIFACTS_SHA256.txt and
inspects every feedback tensor (labels, flips, L-inf norms).

Usage:
    python smart_gym/verify_experiments.py              # committed evidence only
    python smart_gym/verify_experiments.py --artifacts  # also downloaded artifacts
"""
from pathlib import Path
import argparse, csv, hashlib, json, sys
import numpy as np

REPO = Path(__file__).resolve().parents[1]


class Audit:
    def __init__(self):
        self.n, self.failures, self.notes = 0, [], []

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


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def code_hashes():
    """Map script SHA-256 -> repository path, for provenance checks."""
    out = {sha(p): str(p.relative_to(REPO)) for p in (REPO / "smart_gym" / "code").glob("*.py")}
    out[sha(REPO / "code" / "run_study.py")] = "code/run_study.py"
    # code/run_gym.py differs from the executed version only by the portable default
    # for --original-study added when the repository became standalone. Undo that one
    # change and hash again, so the executed Original Gym script remains verifiable.
    text = (REPO / "code" / "run_gym.py").read_bytes().replace(
        b'ap.add_argument("--original-study",type=Path,default=Path(__file__).resolve().parent)',
        b'ap.add_argument("--original-study",type=Path,required=True)')
    out[hashlib.sha256(text).hexdigest()] = "code/run_gym.py (as executed: --original-study required)"
    export = json.loads((REPO / "docs" / "EXPORT_PROVENANCE.json").read_text())
    for item in export["files"]:
        if item["path"].startswith("smart_gym/code/"):
            if sha(REPO / item["path"]) != item["export_sha256"]:
                raise ValueError("Exported source checksum mismatch: " + item["path"])
            out[item["original_sha256"]] = item["path"] + " (documented path-only export)"
    return out


def artifact_list():
    entries = {}
    for line in (REPO / "experiments" / "ARTIFACTS_SHA256.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            digest, size, path = line.split(maxsplit=2)
            entries[path] = (digest, int(size))
    return entries


def verify_training_run(a, run, hashes, artifacts, check_artifacts):
    name = run.name
    proto = json.loads((run / "protocol.json").read_text())
    for key in ("gym_script_sha256", "original_model_and_pgd_script_sha256"):
        a.check(proto["input_hashes"][key] in hashes, f"{name}: {key} matches committed code")
    split = json.loads((run / "split.json").read_text())
    T = np.array(split["T_indices"])
    sessions, attempts = rows(run / "sessions.csv"), rows(run / "attempts.csv")
    feedback = rows(run / "feedback_sessions.csv")
    for m in sorted({r["model"] for r in sessions}):
        ms = sorted([r for r in sessions if r["model"] == m], key=lambda r: int(r["session"]))
        T0, V0 = float(ms[0]["T_balanced_accuracy"]), float(ms[0]["V_balanced_accuracy"])
        d0 = np.load(run / "clean_logits" / f"{m}_D0.npz")
        y_train = d0["official_train_labels"].astype(int)
        a.close(ba(d0["official_train_logits"][T], y_train[T]), T0, f"{name} {m} D0 fitting BA")
        a.close(ba(d0["validation_logits"], d0["validation_labels"]), V0, f"{name} {m} D0 validation BA")
        for r in [r for r in attempts if r["model"] == m]:
            tag = f"{m}_session{r['session']}_attempt{r['attempt']}"
            c = np.load(run / "clean_logits" / f"{tag}.npz")
            tba = ba(c["official_train_logits"][T], c["official_train_labels"][T])
            vba = ba(c["validation_logits"], c["validation_labels"])
            a.close(tba, r["T_BA"], f"{name} {tag} fitting BA")
            a.close(vba, r["V_BA"], f"{name} {tag} validation BA")
            passed = (T0 - tba <= 0.01 + 1e-12) and (V0 - vba <= 0.02 + 1e-12)
            a.check(passed == (r["guards_pass"] == "True"), f"{name} {tag} guard decision")
            v = np.load(run / "validation_logits" / f"{tag}.npz")
            y = v["labels"].astype(int)
            robust = [ba(v["attacked_logits"][j], y) for j, e in enumerate(v["epsilon_255"]) if e > 0]
            a.close(np.mean(robust), r["validation_mean_robust_BA"], f"{name} {tag} validation robust mean")
            for j, e in enumerate(v["epsilon_255"]):
                a.check(v["linf_255"][j].max() <= e + 2e-5, f"{name} {tag} perturbation norm at {e}/255")
                if j:
                    prev = (v["attacked_logits"][j - 1] >= 0) != y
                    a.check(not np.any(prev & ((v["attacked_logits"][j] >= 0) == y)),
                            f"{name} {tag} attack monotone in budget at {e}/255")
        for r in ms[1:]:
            ok = [x for x in attempts if x["model"] == m and x["session"] == r["session"] and x["guards_pass"] == "True"]
            a.check(len(ok) == 1 and ok[0]["attempt"] == r["accepted_attempt"], f"{name} {m} D{r['session']} accepted attempt")
        sel = json.loads((run / f"{m}_selection.json").read_text())
        best = max(ms, key=lambda r: (float(r["validation_mean_robust_BA"]), float(r["V_balanced_accuracy"]), -int(r["session"])))
        a.check(int(best["session"]) == sel["selected_session"], f"{name} {m} validation-only checkpoint selection")
        a.check(sel["accepted_sessions"] == len(ms) - 1, f"{name} {m} accepted-session count")
        cumulative = 0
        for f in sorted([f for f in feedback if f["model"] == m], key=lambda f: int(f["session"])):
            s = int(f["session"])
            if f["accepted_feedback"] == "True":
                cumulative += int(f["new_feedback_count"])
                h = run / "feedback" / f"{m}_history_D{s}.json"
                if h.exists():
                    hist = json.loads(h.read_text())
                    idx = np.array(hist["official_train_indices"])
                    a.check(hist["n"] == cumulative == int(f["cumulative_coach_examples_after"]), f"{name} {m} D{s} cumulative feedback")
                    a.check(np.array_equal(np.array(hist["labels"]), y_train[idx]), f"{name} {m} D{s} feedback carries original labels")
                    a.check(set(idx.tolist()) <= set(T.tolist()), f"{name} {m} D{s} feedback sources in fitting set")
            fb = run / "feedback" / f"{m}_session{s}.npz"
            if check_artifacts:
                if not fb.exists():
                    a.check(False, f"{name}: missing downloaded artifact {fb.relative_to(REPO)}")
                    continue
                d = np.load(fb)
                idx, lab, eps = d["official_train_indices"], d["labels"].astype(int), float(d["epsilon_255"])
                a.check(np.array_equal(lab, y_train[idx]), f"{name} {m} S{s} tensor labels = original labels")
                a.check(np.all(d["clean_predictions"] == lab) and np.all(d["attacked_predictions"] != lab), f"{name} {m} S{s} clean-correct sources, real flips")
                linf = np.abs(d["attacked"].astype(np.float64) - d["original_clean_uint8"].astype(np.float64) / 255).reshape(len(idx), -1).max(1) * 255
                a.check(linf.max() <= eps + 2e-5, f"{name} {m} S{s} feedback L-inf {linf.max():.6f} <= {eps}")
                a.check(len(idx) == int(f["new_feedback_count"]), f"{name} {m} S{s} feedback count")
        sc = run / "smart_control"
        for sdir in sorted(sc.glob(f"{m}_session*")) if sc.exists() else []:
            j = json.loads((sdir / "controller_summary.json").read_text())
            cfg = j["config"]
            for q in j["queries"]:
                rule = min(q["normal_asr"], q["pneumonia_asr"]) >= cfg["min_class_asr"] and q["balanced_asr"] >= cfg["target_balanced_asr"]
                a.check(rule == q["passing"], f"{name} {sdir.name} pass rule at {q['epsilon_255']}/255")
            passing = [q["epsilon_255"] for q in j["queries"] if q["passing"]]
            a.check(j["selected_epsilon_255"] == (min(passing) if passing else None), f"{name} {sdir.name} smallest passing budget")
            s = int(sdir.name.split("session")[1])
            used = [f for f in feedback if f["model"] == m and int(f["session"]) == s]
            if used:
                a.close(used[0]["epsilon_255"], j["selected_epsilon_255"], f"{name} {sdir.name} feedback uses selected budget")


def verify_common_test(a, run, artifacts):
    proto = json.loads((run / "evaluation_protocol.json").read_text())
    curves = rows(run / "shared_apgd_test_curves.csv")
    labels = list(dict.fromkeys((r["method"], r["model"]) for r in curves))
    for lab in labels:
        rr = [r for r in curves if (r["method"], r["model"]) == lab]
        lab = " ".join(lab)
        a.check(sorted(float(r["epsilon_255"]) for r in rr) == sorted(proto["epsilons_255"]), f"{run.name} {lab} budget grid")
        for r in rr:
            a.close((float(r["recall_normal"]) + float(r["recall_pneumonia"])) / 2, r["balanced_accuracy"], f"{run.name} {lab} BA at {r['epsilon_255']}")
            a.check(float(r["max_realized_linf_255"]) <= float(r["epsilon_255"]) + 1e-3, f"{run.name} {lab} norm")
            a.check(int(r["n_test"]) == 624, f"{run.name} {lab} full test set")
    # every evaluated checkpoint hash must be a committed artifact checksum
    known = {d for d, _ in artifacts.values()}
    for lab, digest in proto.get("checkpoint_sha256", {}).items():
        a.check(digest in known, f"{run.name}: checkpoint of '{lab}' is a listed release artifact")


def summary_tables():
    out = {}
    for name in ["common_apgd_original_smart_guardD5_seed42", "common_apgd_resnet_originalD0_guardD4_seed42", "shared_apgd_comparison_seed42"]:
        p = REPO / "experiments" / name / "shared_apgd_test_curves.csv"
        if not p.exists():
            continue
        rr = rows(p)
        key = "method" if "method" in rr[0] else None
        table = {}
        for lab in dict.fromkeys(f"{r[key]} {r['model']}" for r in rr):
            sub = [r for r in rr if f"{r[key]} {r['model']}" == lab]
            clean = [float(r["balanced_accuracy"]) for r in sub if float(r["epsilon_255"]) == 0][0]
            rob = [float(r["balanced_accuracy"]) for r in sub if float(r["epsilon_255"]) > 0]
            table[lab] = {"clean_BA": round(100 * clean, 2), "mean_robust_BA": round(100 * float(np.mean(rob)), 2)}
        out[name] = table
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artifacts", action="store_true", help="also verify downloaded checkpoints and feedback tensors")
    args = ap.parse_args()
    a, hashes, artifacts = Audit(), code_hashes(), artifact_list()
    exp = REPO / "experiments"
    training = sorted(p for p in exp.iterdir() if (p / "protocol.json").exists())
    tests = sorted(p for p in exp.iterdir() if (p / "evaluation_protocol.json").exists())
    for run in training:
        verify_training_run(a, run, hashes, artifacts, args.artifacts)
    for run in tests:
        verify_common_test(a, run, artifacts)
    # same-platform determinism: every run's D0 checkpoint is bit-identical per architecture
    for arch in ("compact_cnn", "resnet18"):
        d0 = {d for p, (d, _) in artifacts.items() if p.endswith(f"/checkpoints/{arch}_D0.pt")}
        a.check(len(d0) == 1, f"{arch}: D0 checkpoint identical across all runs")
    if args.artifacts:
        for path, (digest, size) in artifacts.items():
            p = REPO / path
            a.check(p.exists() and p.stat().st_size == size and sha(p) == digest, f"artifact checksum: {path}")
    report = {"status": "passed" if not a.failures else "failed", "checks_total": a.n,
              "checks_passed": a.n - len(a.failures), "failures": a.failures,
              "training_runs": [p.name for p in training], "common_tests": [p.name for p in tests],
              "artifacts_checked": args.artifacts, "common_test_summary_percent": summary_tables()}
    print(json.dumps(report, indent=2))
    sys.exit(0 if not a.failures else 1)


if __name__ == "__main__":
    main()
