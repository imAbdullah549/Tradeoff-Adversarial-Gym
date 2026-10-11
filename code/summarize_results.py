"""Summarize saved Gym evidence without fitting models or choosing on test."""
from pathlib import Path
import argparse, csv, json

GRID = (.5, 1., 2., 4.)

def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--destination", type=Path, help="Separate derived-summary destination; defaults to --out.")
    a = ap.parse_args(); out = a.out
    complete = json.loads((out / "COMPLETE.json").read_text())
    assert complete["status"] == "complete"
    sessions = read_csv(out / "sessions.csv")
    tests = read_csv(out / "test_curves.csv")
    feedback = read_csv(out / "feedback_sessions.csv")
    result = {"status": "complete", "common_mean_attack_budgets_255": list(GRID),
        "note": "Test results summarize the frozen protocol; checkpoint selection uses validation only. All changes are percentage points. The mean excludes zero and 8/255.",
        "models": {}}
    flat = []
    for name, accepted in complete["accepted_sessions"].items():
        selection = json.loads((out / f"{name}_selection.json").read_text())
        trajectory = []
        for s in sorted((r for r in sessions if r["model"] == name), key=lambda r: int(r["session"])):
            k = int(s["session"])
            curve = [r for r in tests if r["model"] == name and int(r["session"]) == k]
            clean = next(r for r in curve if float(r["epsilon_255"]) == 0)
            measured = [r for r in curve if float(r["epsilon_255"]) in GRID]
            assert len(measured) == len(GRID)
            f = next((r for r in feedback if r["model"] == name and int(r["session"]) == k and r["accepted_feedback"] == "True"), None)
            row = {"model": name, "session": k, "selected_by_validation": k == selection["selected_session"],
                "accepted_attempt": int(s["accepted_attempt"]), "control_epsilon_255": float(s["selected_control_epsilon_255"]),
                "fitting_clean_accuracy": float(s["T_accuracy"]), "fitting_clean_BA": float(s["T_balanced_accuracy"]),
                "original_train_clean_accuracy": float(s["original_train_accuracy"]), "original_train_clean_BA": float(s["original_train_balanced_accuracy"]),
                "validation_clean_BA": float(s["V_balanced_accuracy"]), "validation_mean_robust_BA": float(s["validation_mean_robust_BA"]),
                "test_clean_accuracy": float(clean["full_accuracy"]), "test_clean_BA": float(clean["full_balanced_accuracy"]),
                "test_mean_robust_BA": sum(float(r["full_balanced_accuracy"]) for r in measured) / len(measured),
                "new_accepted_coach_examples": int(f["new_feedback_count"]) if f else 0,
                "cumulative_coach_examples": int(f["cumulative_coach_examples_after"]) if f else 0,
                "augmented_training_examples": int(f["augmented_training_examples_after"]) if f else 3769}
            trajectory.append(row)
        d0 = trajectory[0]
        for row in trajectory:
            row["fitting_clean_BA_drop_pp"] = 100 * (d0["fitting_clean_BA"] - row["fitting_clean_BA"])
            row["original_train_clean_BA_drop_pp"] = 100 * (d0["original_train_clean_BA"] - row["original_train_clean_BA"])
            row["test_clean_BA_change_pp"] = 100 * (row["test_clean_BA"] - d0["test_clean_BA"])
            row["test_mean_robust_BA_gain_pp"] = 100 * (row["test_mean_robust_BA"] - d0["test_mean_robust_BA"])
            row["validation_mean_robust_BA_gain_pp"] = 100 * (row["validation_mean_robust_BA"] - d0["validation_mean_robust_BA"])
            flat.append(row)
        result["models"][name] = {"accepted_sessions": accepted, "update_attempts": selection["attempts"],
            "stop_reason": selection["stop_reason"], "selected_session": selection["selected_session"],
            "selected_summary": next(r for r in trajectory if r["session"] == selection["selected_session"]), "trajectory": trajectory}
    destination = a.destination or out
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "final_results_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (destination / "final_results_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]), lineterminator='\n'); w.writeheader(); w.writerows(flat)
    print(json.dumps({name: data["selected_summary"] for name, data in result["models"].items()}, indent=2))

if __name__ == "__main__":
    main()
