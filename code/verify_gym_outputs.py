"""Independent, CPU-only reconciliation of Adversarial Gym evidence.

No torch import, checkpoint inference, training, or GPU operations are performed.
Pass --allow-partial during execution to inspect models with finished selections;
partial reports print to stdout and never replace final verification.json.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

METRIC_TOL = 1e-10
LOGIT_TOL = 1e-4
MARGIN_TOL = 1e-5
NORM_255_TOL = 2e-5
GUARD_TOL = 1e-12


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_csv(path):
    if not Path(path).exists():
        return []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


def metrics(z, y):
    z = np.asarray(z)
    y = np.asarray(y, dtype=np.int64)
    pred = (z >= 0).astype(np.int64)
    return {
        "accuracy": float(np.mean(pred == y)),
        "balanced_accuracy": float(np.mean([np.mean(pred[y == c] == c) for c in (0, 1)])),
        "auroc": float(roc_auc_score(y, z)),
    }


def rate(wrong, mask, y):
    if not all(np.any(mask & (y == c)) for c in (0, 1)):
        return None
    return float(np.mean([np.mean(wrong[mask & (y == c)]) for c in (0, 1)]))


class Audit:
    def __init__(self):
        self.counts = Counter()
        self.failures = []
        self.coverage_counts = Counter()
        self.limits = []

    def check(self, condition, label, detail=None):
        passed = bool(condition)
        self.counts["checks_total"] += 1
        self.counts["checks_passed" if passed else "checks_failed"] += 1
        if not passed:
            self.failures.append({"check": label, "detail": detail})
        return passed

    def same(self, a, b, label):
        return self.check(np.array_equal(a, b), label)

    def close(self, a, b, label, tolerance=METRIC_TOL):
        missing_b = b is None or (isinstance(b, str) and b == "")
        if a is None or missing_b:
            return self.check(a is None and missing_b, label)
        difference = float(np.max(np.abs(np.asarray(a, dtype=float)-np.asarray(b, dtype=float))))
        return self.check(np.isfinite(difference) and difference <= tolerance, label,
                          {"maximum_absolute_difference": difference, "tolerance": tolerance})

    def stage(self, name, function):
        try:
            function()
        except Exception as e:
            self.check(False, name + ": exception", f"{type(e).__name__}: {e}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--gym-script", type=Path, default=Path(__file__).resolve().parent / "run_gym.py")
    p.add_argument("--model-script", type=Path, default=Path(__file__).resolve().parents[2] / "EVOLEARN-Explaining-Adversarial-Attacks/code/run_study.py")
    args = p.parse_args()
    out = args.out
    complete_path = out / "COMPLETE.json"
    complete = read_json(complete_path) if complete_path.exists() else None
    if complete is None and not args.allow_partial:
        raise SystemExit("COMPLETE.json is absent. Use --allow-partial for a non-final audit.")
    partial = complete is None
    a = Audit()
    protocol = read_json(out / "protocol.json")
    split = read_json(out / "split.json")
    data = read_npz(args.data)
    train, val, test = (data[f"{s}_images"] for s in ("train", "val", "test"))
    y, vy_all, test_y = (data[f"{s}_labels"].reshape(-1).astype(np.int64) for s in ("train", "val", "test"))
    T, P, C, V = (np.asarray(split[k], dtype=np.int64) for k in
                   ("T_indices", "P_indices", "control_panel_indices", "validation_indices"))
    vy = vy_all[V]
    tables = {key: read_csv(out / f"{key}.csv") for key in
              ("sessions", "attempts", "feedback_sessions", "validation_curves", "test_curves", "control_queries")}
    selections = {name: read_json(out / f"{name}_selection.json") for name in protocol["models"]
                  if (out / f"{name}_selection.json").exists()}
    audited_models = list(selections) if partial else list(protocol["models"])
    if partial:
        a.limits.append("Running models without a final selection are excluded from this partial snapshot.")
    provenance_rows = []

    def dataset_stage():
        a.check(sha256(args.data) == protocol["input_hashes"]["dataset_sha256"], "dataset SHA256")
        def source_matches(path, expected):
            raw = path.read_bytes(); lf = raw.replace(b'\r\n', b'\n')
            return expected in {hashlib.sha256(b).hexdigest() for b in (raw, lf, lf.replace(b'\n', b'\r\n'))}
        a.check(source_matches(args.gym_script, protocol["input_hashes"]["gym_script_sha256"]), "Gym source SHA256, allowing LF/CRLF-only normalization")
        a.check(source_matches(args.model_script, protocol["input_hashes"]["original_model_and_pgd_script_sha256"]), "imported model/PGD source SHA256, allowing LF/CRLF-only normalization")
        a.same(np.sort(np.r_[T, P]), np.arange(len(y)), "T and P partition original training indices")
        a.check(len(T) == len(np.unique(T)) and len(P) == len(np.unique(P)), "unique T/P indices")
        a.check(not set(T) & set(P), "T/P disjoint indices")
        train_hashes = [hashlib.sha256(image.tobytes()).hexdigest() for image in train]
        t_hashes, p_hashes = ({train_hashes[i] for i in ids} for ids in (T, P))
        a.check(not t_hashes & p_hashes, "no exact pixel duplicate across T/P")
        a.check(set(C) <= set(P) and len(C) == len(np.unique(C)), "unique control sources are P only")
        a.same(np.bincount(y[C], minlength=2), [128, 128], "control panel class counts")
        expected_v = [i for i, image in enumerate(val)
                      if hashlib.sha256(image.tobytes()).hexdigest() not in set(train_hashes)]
        a.same(V, expected_v, "validation excludes all original-training pixel duplicates")
        a.check(len(V) == 516, "validation count")
        test_hashes = {hashlib.sha256(image.tobytes()).hexdigest() for image in test}
        a.check(not t_hashes & test_hashes, "no pixel-identical fitting/test images")
        # Chunked sufficient statistics avoid allocating a large float64 image copy.
        total = 0.0
        squared = 0.0
        count = 0
        for lo in range(0, len(T), 64):
            pixels = train[T[lo:lo+64]].astype(np.float64) / 255
            total += pixels.sum()
            squared += np.square(pixels).sum()
            count += pixels.size
        mean = total/count
        std = np.sqrt(squared/count-mean*mean)
        a.close(mean, split["norm_fit_on_T_only"]["mean"], "T-only mean")
        a.close(std, split["norm_fit_on_T_only"]["std"], "T-only standard deviation")
        for label, ids in (("T", T), ("P", P), ("control", C)):
            a.check(len(ids) == split["counts"][label]["n"], label + " count metadata")
            a.same(np.bincount(y[ids], minlength=2), split["counts"][label]["class_counts"], label + " class metadata")

    a.stage("dataset and separation", dataset_stage)
    clean_cache = {}

    def clean_artifact(tag):
        if tag not in clean_cache:
            d = read_npz(out / "clean_logits" / f"{tag}.npz")
            a.same(d["official_train_labels"], y, tag + ": original labels")
            a.same(d["validation_labels"], vy, tag + ": validation labels")
            for field, expected in (("T_indices", T), ("P_indices", P), ("validation_indices", V)):
                a.same(d[field], expected, tag + ": " + field)
            a.check(np.isfinite(d["official_train_logits"]).all() and np.isfinite(d["validation_logits"]).all(), tag + ": finite clean logits")
            m = {key: metrics(d["official_train_logits"][ids], y[ids]) for key, ids in
                 (("T", T), ("P", P), ("original_train", np.arange(len(y))))}
            m["V"] = metrics(d["validation_logits"], vy)
            clean_cache[tag] = (d, m)
            a.coverage_counts["clean_logit_artifacts"] += 1
        return clean_cache[tag]

    def session_tag(name, record):
        session = int(record["session"])
        return f"{name}_D0" if session == 0 else f"{name}_session{session}_attempt{record['accepted_attempt']}"

    def curve_artifact(kind, tag, expected_y, baseline_correct, csv_rows=None):
        d = read_npz(out / f"{kind}_logits" / f"{tag}.npz")
        grid = np.asarray(protocol[f"{kind}_attack_grid_255"], dtype=float)
        a.same(d["labels"], expected_y, tag + ": curve labels")
        a.same(d["epsilon_255"], grid, tag + ": fixed " + kind + " grid")
        clean = d["clean_logits"]
        current = (clean >= 0) == expected_y
        a.same(d["current_correct"], current, tag + ": current-correct cohort")
        a.same(d["baseline_correct"], baseline_correct, tag + ": baseline-correct cohort")
        a.check(d["attacked_logits"].shape == (len(grid), len(expected_y)), tag + ": attack-logit shape")
        a.check(d["linf_255"].shape == (len(grid), len(expected_y)), tag + ": norm shape")
        a.check(np.isfinite(d["attacked_logits"]).all() and np.isfinite(d["linf_255"]).all(), tag + ": finite curve arrays")
        if csv_rows is not None:
            a.check(len(csv_rows) == len(grid), tag + ": complete CSV curve")
        last_margin = -(2*expected_y-1)*clean
        baccs = []
        for j, budget in enumerate(grid):
            z = d["attacked_logits"][j]
            norm = d["linf_255"][j]
            wrong = (z >= 0) != expected_y
            observed = metrics(z, expected_y)
            margin = -(2*expected_y-1)*z
            a.check(np.all(margin >= last_margin-MARGIN_TOL), f"{tag}: retained margin at {budget}")
            last_margin = margin
            a.check(np.all(norm >= 0) and np.all(norm <= budget+NORM_255_TOL), f"{tag}: norm at {budget}")
            a.check(not np.any((~current) & (~wrong)), f"{tag}: clean errors cannot count as robustly repaired at {budget}")
            if budget == 0:
                a.same(z, clean, tag + ": zero-budget clean endpoint")
                a.same(norm, np.zeros(len(norm)), tag + ": zero-budget norm")
            else:
                baccs.append(observed["balanced_accuracy"])
            if csv_rows is not None:
                matching = [r for r in csv_rows if float(r["epsilon_255"]) == budget]
                a.check(len(matching) == 1, f"{tag}: one CSV record at {budget}")
                r = matching[0]
                for metric_name in ("accuracy", "balanced_accuracy"):
                    a.close(observed[metric_name], r["full_"+metric_name], f"{tag}: {metric_name} at {budget}")
                a.close(rate(wrong, current, expected_y), r["conditional_balanced_asr"], f"{tag}: conditional BASR at {budget}")
                a.close(float(wrong[current].mean()) if current.any() else None, r["conditional_asr"], f"{tag}: pooled conditional ASR at {budget}")
                a.close(rate(wrong, baseline_correct, expected_y), r["baseline_correct_balanced_failure_rate"], f"{tag}: fixed-baseline failure rate at {budget}")
                for mask, prefix in ((current, "eligible"), (baseline_correct, "baseline_correct")):
                    for c, label in ((0, "normal"), (1, "pneumonia")):
                        a.check(int(r[prefix+"_"+label]) == int(np.sum(mask & (expected_y == c))), f"{tag}: {prefix} {label} denominator")
                a.close(float(norm.max()), r["max_realized_linf_255"], f"{tag}: reported maximum norm")
                a.check(int(r["gradient_image_evaluations"]) == (0 if budget == 0 else len(expected_y)*40), f"{tag}: gradient count")
            a.coverage_counts[kind+"_budget_rows"] += 1
        return float(np.mean(baccs)), d

    for name in audited_models:
        def model_stage(name=name):
            selection = selections[name]
            n = int(selection["accepted_sessions"])
            ss = sorted([r for r in tables["sessions"] if r["model"] == name], key=lambda r: int(r["session"]))
            aa = sorted([r for r in tables["attempts"] if r["model"] == name], key=lambda r: (int(r["session"]), int(r["attempt"])))
            ff = sorted([r for r in tables["feedback_sessions"] if r["model"] == name], key=lambda r: int(r["session"]))
            a.same([int(r["session"]) for r in ss], np.arange(n+1), name + ": complete accepted-session sequence including D0")
            by_session = {int(r["session"]): r for r in ss}
            base_d, base_m = clean_artifact(f"{name}_D0")
            vbaseline = (base_d["validation_logits"] >= 0) == vy
            for r in ss:
                session = int(r["session"])
                d, m = clean_artifact(session_tag(name, r))
                for cohort in ("T", "P", "original_train", "V"):
                    for metric_name, value in m[cohort].items():
                        a.close(value, r[f"{cohort}_{metric_name}"], f"{name} D{session}: {cohort} {metric_name}")
                a.check(base_m["T"]["balanced_accuracy"]-m["T"]["balanced_accuracy"] <= .01+GUARD_TOL, f"{name} D{session}: accepted T guard")
                a.check(base_m["V"]["balanced_accuracy"]-m["V"]["balanced_accuracy"] <= .02+GUARD_TOL, f"{name} D{session}: accepted V guard")
                a.check((out/"checkpoints"/f"{name}_D{session}.pt").is_file(), f"{name} D{session}: checkpoint exists")
                vr = [v for v in tables["validation_curves"] if v["model"] == name and int(v["session"]) == session]
                rmean, curve = curve_artifact("validation", session_tag(name, r), vy, vbaseline, vr)
                a.close(curve["clean_logits"], d["validation_logits"], f"{name} D{session}: clean/curve endpoint", LOGIT_TOL)
                a.close(rmean, r["validation_mean_robust_BA"], f"{name} D{session}: four-budget validation mean")
                a.coverage_counts["accepted_defenders_including_D0"] += 1
            for r in aa:
                session, attempt = int(r["session"]), int(r["attempt"])
                tag = f"{name}_session{session}_attempt{attempt}"
                d, m = clean_artifact(tag)
                td = base_m["T"]["balanced_accuracy"]-m["T"]["balanced_accuracy"]
                vd = base_m["V"]["balanced_accuracy"]-m["V"]["balanced_accuracy"]
                passed = td <= .01+GUARD_TOL and vd <= .02+GUARD_TOL
                for key, value in (("T_BA", m["T"]["balanced_accuracy"]), ("V_BA", m["V"]["balanced_accuracy"]), ("T_BA_drop_vs_baseline", td), ("V_BA_drop_vs_baseline", vd)):
                    a.close(value, r[key], tag + ": " + key)
                a.check(passed == (r["guards_pass"] == "True"), tag + ": recomputed acceptance")
                steps, lr = (40, 1e-4) if attempt == 1 else (20, 5e-5)
                a.check(attempt in (1, 2) and int(r["steps"]) == steps, tag + ": update/retry steps")
                a.close(lr, r["lr"], tag + ": update/retry learning rate")
                a.check(int(r["training_examples"]) == 64*steps and int(r["training_optimizer_steps"]) == steps, tag + ": update cost")
                if passed:
                    a.check(session in by_session and int(by_session[session]["accepted_attempt"]) == attempt, tag + ": accepted archive membership")
                else:
                    rmean, _ = curve_artifact("validation", tag, vy, vbaseline)
                    a.close(rmean, r["validation_mean_robust_BA"], tag + ": rejected-attempt robust mean")
                a.coverage_counts["update_attempts"] += 1
            for session in {int(r["session"]) for r in aa}:
                ar = [r for r in aa if int(r["session"]) == session]
                a.same([int(r["attempt"]) for r in ar], list(range(1, len(ar)+1)), f"{name} session{session}: retry sequence")
                a.check(len(ar) <= 2 and sum(r["guards_pass"] == "True" for r in ar) <= 1, f"{name} session{session}: no duplicate accepted retry")
                if len(ar) == 2:
                    a.check(ar[0]["guards_pass"] == "False", f"{name} session{session}: retry only after rejection")
            history_sources, history_labels, history_sessions = [], [], []
            for r in ff:
                session = int(r["session"])
                label = f"{name} feedback{session}"
                d = read_npz(out/"feedback"/f"{name}_session{session}.npz")
                src, labels, pool = d["official_train_indices"], d["labels"], d["pool_indices"]
                pool_y = d["pool_labels"].astype(np.int64)
                a.check(len(pool) == 512 and len(np.unique(pool)) == 512, label + ": 512 unique original sources")
                a.check(set(pool) <= set(T) and not set(pool) & set(P), label + ": fitting-only membership")
                a.same(pool_y, y[pool], label + ": pool trusted labels")
                a.same(np.bincount(pool_y, minlength=2), [256, 256], label + ": balanced pool")
                previous, _ = clean_artifact(session_tag(name, by_session[session-1]))
                a.close(d["pool_clean_logits"], previous["official_train_logits"][pool], label + ": correct generating defender endpoint", LOGIT_TOL)
                expected_pool = []
                for c in (0, 1):
                    priority = np.asarray(split["feedback_class_priorities"][str(c)], dtype=int)
                    expected_pool.extend(priority[(previous["official_train_logits"][priority] >= 0) == bool(c)][:256].tolist())
                a.same(pool, expected_pool, label + ": fixed-priority source selection")
                correct = (d["pool_clean_logits"] >= 0) == pool_y
                flips = (d["pool_attacked_logits"] >= 0) != pool_y
                a.check(correct.all(), label + ": originals clean-correct")
                a.same(d["pool_success"], correct & flips, label + ": actual fooling criterion")
                a.same(src, pool[d["pool_success"]], label + ": selected successful sources")
                a.same(labels, y[src], label + ": every feedback label equals original ground truth")
                a.same(d["original_clean_uint8"], train[src, None], label + ": immutable original uint8 pixels")
                a.check(d["original_clean_uint8"].dtype == np.uint8, label + ": original byte dtype")
                a.same(d["clean_predictions"], (d["pool_clean_logits"][d["pool_success"]] >= 0).astype(int), label + ": saved original predictions")
                a.same(d["clean_predictions"], labels, label + ": saved originals correct")
                a.same(d["attacked_predictions"], (d["pool_attacked_logits"][d["pool_success"]] >= 0).astype(int), label + ": saved attacked predictions")
                a.check(np.all(d["attacked_predictions"] != labels), label + ": stored feedback fooled defender")
                a.same(d["feedback_session"], np.full(len(src), session), label + ": generating-session provenance")
                a.check(str(d["original_split"]) == "official_train_fitting_T", label + ": split provenance")
                clean = train[src, None].astype(np.float32)/255
                attacked = d["attacked"]
                norms = np.max(np.abs(attacked-clean), axis=(1, 2, 3)).astype(np.float64)*255
                eps = float(d["epsilon_255"])
                a.check(np.isfinite(attacked).all() and attacked.min() >= 0 and attacked.max() <= 1, label + ": actual tensor pixel range")
                a.check(np.all(norms <= eps+NORM_255_TOL), label + ": actual tensor norm from original source")
                a.close(norms, d["pool_linf_255"][d["pool_success"]], label + ": selected norms agree with pool metadata", NORM_255_TOL)
                a.check(np.all(d["pool_linf_255"] >= 0) and np.all(d["pool_linf_255"] <= eps+NORM_255_TOL), label + ": full pool norm bounds")
                a.close(eps, r["epsilon_255"], label + ": budget metadata")
                a.close(float(d["pool_linf_255"].max()), r["max_linf_255"], label + ": reported maximum pool norm")
                a.check(len(src) == int(r["new_feedback_count"]), label + ": feedback count")
                for c, word in ((0, "normal"), (1, "pneumonia")):
                    a.check(int(np.sum(labels == c)) == int(r["successful_"+word]), label + ": successful " + word)
                a.check(len(history_sources) == int(r["history_before"]), label + ": history before attempt")
                accepted = r["accepted_feedback"] == "True"
                a.check(accepted == (session in by_session), label + ": append only accepted feedback")
                for i, source_index in enumerate(src):
                    provenance_rows.append({
                        "model": name,
                        "session": session,
                        "accepted": accepted,
                        "original_train_index": int(source_index),
                        "true_label": int(labels[i]),
                        "source_clean_prediction": int(d["clean_predictions"][i]),
                        "attacked_prediction": int(d["attacked_predictions"][i]),
                        "max_linf_255": float(norms[i]),
                        "epsilon_255": eps,
                    })
                if accepted:
                    history_sources.extend(src.tolist())
                    history_labels.extend(labels.tolist())
                    history_sessions.extend([session]*len(src))
                    h = read_json(out/"feedback"/f"{name}_history_D{session}.json")
                    a.same(h["official_train_indices"], history_sources, label + ": no source eviction or retry duplication")
                    a.same(h["labels"], history_labels, label + ": history trusted labels")
                    a.same(h["feedback_session"], history_sessions, label + ": exact accepted-session history")
                    a.check(h["n"] == len(history_sources), label + ": complete stored history")
                    a.check(h["augmented_training_examples"] == len(T)+len(history_sources), label + ": original T retained in augmentation")
                    a.check(h["original_T_preserved"] and h["all_accepted_coach_examples_retained"], label + ": declared retention invariants")
                    a.coverage_counts["accepted_feedback_examples"] += len(src)
                a.check(len(set(zip(history_sessions, history_sources))) == len(history_sources), label + ": unique source/session pairs")
                for key, value in (("cumulative_coach_examples_after", len(history_sources)), ("augmented_training_examples_after", len(T)+len(history_sources)), ("unique_coach_source_ids_after", len(set(history_sources)))):
                    a.check(int(r[key]) == value, label + ": " + key)
                a.coverage_counts["generated_feedback_examples"] += len(src)
                a.coverage_counts["feedback_artifacts"] += 1
            control_rows = [r for r in tables["control_queries"] if r["model"] == name]
            for session in sorted({int(r["session"]) for r in control_rows}):
                cr = [r for r in control_rows if int(r["session"]) == session]
                path = out/"control_logits"/f"{name}_session{session}.npz"
                if not path.exists():
                    a.check("no evaluated control policy" in selection["stop_reason"], f"{name} control{session}: explicit missing-target outcome")
                    a.limits.append(f"{name} control{session}: unattained-target search lacks saved coalition-free per-image control logits; query counts checked only.")
                    for r in cr:
                        q = .5*(int(r["success_normal"])/int(r["eligible_normal"])+int(r["success_pneumonia"])/int(r["eligible_pneumonia"]))
                        a.close(q, r["balanced_asr"], f"{name} control{session}: unsuccessful query BASR")
                    continue
                d = read_npz(path)
                a.same(d["labels"], y[C], f"{name} control{session}: P-only original labels")
                previous, _ = clean_artifact(session_tag(name, by_session[session-1]))
                a.close(d["clean_logits"], previous["official_train_logits"][C], f"{name} control{session}: generating model endpoint", LOGIT_TOL)
                eligible = (d["clean_logits"] >= 0) == y[C]
                a.same(d["eligible"], eligible, f"{name} control{session}: fixed eligibility")
                qvalues = []
                old_margin = -(2*y[C]-1)*d["clean_logits"]
                for j, budget in enumerate(d["budgets_255"]):
                    logits = d["attacked_logits"][j]
                    norm = d["linf_255"][j]
                    q = rate((logits >= 0) != y[C], eligible, y[C])
                    qvalues.append(q)
                    matching = [r for r in cr if float(r["epsilon_255"]) == budget]
                    a.check(len(matching) == 1, f"{name} control{session}: unique budget query")
                    r = matching[0]
                    a.close(q, r["final_archive_balanced_asr"], f"{name} control{session}: final archive BASR")
                    query_q = .5*(int(r["success_normal"])/int(r["eligible_normal"])+int(r["success_pneumonia"])/int(r["eligible_pneumonia"]))
                    a.close(query_q, r["balanced_asr"], f"{name} control{session}: original query BASR")
                    a.check(q+METRIC_TOL >= query_q, f"{name} control{session}: archive cannot lose known successes")
                    for c, word in ((0, "normal"), (1, "pneumonia")):
                        a.check(int(r["eligible_"+word]) == int(np.sum(eligible & (y[C] == c))), f"{name} control{session}: fixed " + word + " denominator")
                    a.check(np.all(norm >= 0) and np.all(norm <= budget+NORM_255_TOL), f"{name} control{session}: budget feasibility")
                    margin = -(2*y[C]-1)*logits
                    a.check(np.all(margin >= old_margin-MARGIN_TOL), f"{name} control{session}: monotonic retained margins")
                    old_margin = margin
                    a.coverage_counts["control_budget_rows"] += 1
                passing = [float(b) for b, q in zip(d["budgets_255"], qvalues) if q >= .8]
                a.check(bool(passing), f"{name} control{session}: target attained")
                chosen = min(passing)
                fr = [r for r in ff if int(r["session"]) == session]
                if fr:
                    a.close(chosen, fr[0]["epsilon_255"], f"{name} control{session}: weakest sampled passing budget")
                    a.close(qvalues[list(d["budgets_255"]).index(chosen)], fr[0]["control_BASR"], f"{name} control{session}: selected BASR")
                a.check(len([r for r in cr if r["phase"] == "midpoint"]) == 3, f"{name} control{session}: three midpoint evaluations")
            if not partial:
                test_base = read_npz(out/"test_logits"/f"{name}_D0.npz")
                baseline_correct = (test_base["clean_logits"] >= 0) == test_y
                for r in ss:
                    session = int(r["session"])
                    tr = [z for z in tables["test_curves"] if z["model"] == name and int(z["session"]) == session]
                    curve_artifact("test", f"{name}_D{session}", test_y, baseline_correct, tr)
            chosen = max(ss, key=lambda r: (float(r["validation_mean_robust_BA"]), float(r["V_balanced_accuracy"]), -int(r["session"])))
            a.check(int(chosen["session"]) == int(selection["selected_session"]), name + ": validation-only best checkpoint with specified ties")
            a.check(int(selection["attempts"]) == len(aa), name + ": all rejected/retried attempts recorded")
            a.coverage_counts["completed_model_trajectories"] += 1

        a.stage(name + " model artifacts", model_stage)

    if not partial:
        def completed_stage():
            a.check(complete["status"] == "complete", "completed execution status")
            a.same(sorted(complete["accepted_sessions"]), sorted(protocol["models"]), "all declared models completed")
            frozen = read_json(out/"trajectories_frozen_before_test.json")
            a.check(frozen["accepted_sessions"] == complete["accepted_sessions"], "frozen and final trajectory lengths")
            for name in protocol["models"]:
                a.check(frozen["model_selections"][name] == selections[name], name + ": selection unchanged after testing")
                a.check(int(complete["accepted_sessions"][name]) == int(selections[name]["accepted_sessions"]), name + ": completion count")
            costs = read_json(out/"costs.json")
            count_models = len(protocol["models"])
            expectations = {
                "baseline_training_examples": len(T)*10*count_models,
                "baseline_optimizer_steps": int(np.ceil(len(T)/64))*10*count_models,
                "gym_training_examples": sum(int(r["training_examples"]) for r in tables["attempts"]),
                "gym_optimizer_steps": sum(int(r["training_optimizer_steps"]) for r in tables["attempts"]),
                "control_gradient_image_evaluations": sum(int(r["gradient_image_evaluations"]) for r in tables["control_queries"]),
                "feedback_gradient_image_evaluations": len(tables["feedback_sessions"])*512*40,
                "validation_gradient_image_evaluations": (count_models+len(tables["attempts"]))*len(V)*40*4,
                "test_gradient_image_evaluations": sum((int(n)+1)*len(test_y)*40*5 for n in complete["accepted_sessions"].values()),
            }
            for key, value in expectations.items():
                a.check(int(costs[key]) == value, "complete cost reconciliation: " + key)
        a.stage("completion, selection, and costs", completed_stage)
    else:
        a.limits.append("Test curves, final freeze record, global costs and unfinished model trajectories await COMPLETE.json.")

    provenance_path = out/"feedback_provenance.csv"
    if not partial:
        with provenance_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "model", "session", "accepted", "original_train_index", "true_label",
                "source_clean_prediction", "attacked_prediction", "max_linf_255", "epsilon_255",
            ])
            writer.writeheader()
            writer.writerows(provenance_rows)
        a.check(len(provenance_rows) == a.coverage_counts["generated_feedback_examples"],
                "lightweight provenance row count covers every generated feedback image")
        a.check(sum(r["accepted"] for r in provenance_rows) == a.coverage_counts["accepted_feedback_examples"],
                "lightweight provenance accepted count equals retained augmentation")

    status = "failed" if a.failures else ("partial_pass" if partial else "passed")
    report = {
        "status": status, "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution_complete": not partial, "audited_models": audited_models,
        "accepted_sessions": {name: selections[name]["accepted_sessions"] for name in audited_models if name in selections},
        "failure_count": len(a.failures), "failures": a.failures, **dict(a.counts),
        "coverage_counts": dict(a.coverage_counts),
        "tolerances": {"metric_absolute": METRIC_TOL, "cross_artifact_logit_absolute": LOGIT_TOL,
                       "retained_margin_absolute": MARGIN_TOL, "raw_norm_in_255_units": NORM_255_TOL,
                       "guard_comparison_absolute": GUARD_TOL, "pixel_range": "exact [0,1] on saved tensors"},
        "coverage": [
            "Input/script hashes; grouped fitting/control partition; validation deduplication; T-only normalization",
            "Clean T/P/original-train/V accuracy, balanced accuracy and AUROC recomputed from saved logits",
            "Original source identities and byte pixels; true labels; correct-clean/incorrect-attacked feedback eligibility",
            "Feedback tensor normalization and raw norms independently recomputed against original source images",
            "All accepted source/session history entries retained exactly once, original T preserved, no retry duplication",
            "Rejected and accepted update guards against the fixed D0 baseline; update/retry steps and costs",
            "Full-cohort curve BA, conditional ASR, fixed-baseline failure, eligibility, bounds and retained-margin monotonicity",
            "Class-balanced 80% controller from final per-image archives and weakest observed passing budget",
            "Four-point validation checkpoint means and selection tie-breaking including D0",
            "Final test trajectories, frozen selection and complete cost reconciliation when execution is complete",
        ],
        "limitations": a.limits + [
            "Data-only verification: no checkpoint forwards, gradient recomputation, training replay or GPU operations.",
            "Prediction checks reconcile saved logits; they do not independently reproduce model inference.",
            "Only feedback attack tensors are stored: validation/test/control norms are checked from saved norm arrays.",
            "Protocol source review supports absence of P/V/test optimizer feedback; artifacts alone do not prove execution history.",
            "Exact-pixel separation is not patient-disjointness verification; no certified robustness or minimum attack claim.",
        ],
        "verifier_sha256": sha256(__file__),
        "lightweight_provenance": {
            "file": provenance_path.name,
            "written": not partial,
            "generated_rows": len(provenance_rows),
            "accepted_rows": sum(r["accepted"] for r in provenance_rows),
            "sha256": sha256(provenance_path) if not partial else None,
            "note": "Class 0 = normal, class 1 = pneumonia. Accepted rows entered cumulative training history; rejected-session rows did not. Norms are recomputed from saved tensors against original source pixels.",
        },
    }
    if not partial:
        (out/"verification.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 1 if a.failures else 0


if __name__ == "__main__":
    sys.exit(main())
