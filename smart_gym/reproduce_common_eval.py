"""Portable launcher for the frozen common APGD-CE test evaluators.

The evaluators in smart_gym/code/ are kept byte-identical to the versions that
produced the recorded results, so they still contain the absolute CSC Roihu
paths they were run with. This launcher imports an evaluator unchanged and only
redirects those path constants to this repository before calling its main():

    SMART      -> smart_gym/                (contains code/smart_attack.py)
    COMPANION  -> code/                     (contains run_study.py)
    CASES      -> experiments/<same run folder names>
    DATAFILE   -> --data
    OUT        -> --out   (must be new or empty; recorded results are never overwritten)

Usage (GPU, from the repository root, after downloading checkpoints.zip):
    python smart_gym/reproduce_common_eval.py compare_guardD5_common_apgd \
        --data .reproduction/data/pneumoniamnist_128.npz --out .reproduction/common_cnn
    python smart_gym/reproduce_common_eval.py compare_resnet_D0_D4_common_apgd \
        --data .reproduction/data/pneumoniamnist_128.npz --out .reproduction/common_resnet

--dry-run resolves and checks every input without importing PyTorch.
Compare the new shared_apgd_test_curves.csv with experiments/<evaluator output>/.
"""
from pathlib import Path
import argparse, hashlib, importlib.util, json, re, sys

REPO = Path(__file__).resolve().parents[1]
EVALUATORS = {
    "compare_guardD5_common_apgd": "common_apgd_original_smart_guardD5_seed42",
    "compare_resnet_D0_D4_common_apgd": "common_apgd_resnet_originalD0_guardD4_seed42",
}
CASE = re.compile(r"\(\s*'([^']+)',\s*SMART / 'results/([^']+)',\s*(\d+)\)")


def cases_from_source(path):
    """Read the (label, run folder, session) list from the evaluator without executing it."""
    return [(lab, REPO / "experiments" / run, int(s)) for lab, run, s in CASE.findall(path.read_text())]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("evaluator", choices=sorted(EVALUATORS))
    ap.add_argument("--data", type=Path, required=True, help="pneumoniamnist_128.npz (see code/download_data.py)")
    ap.add_argument("--out", type=Path, required=True, help="new or empty output directory")
    ap.add_argument("--dry-run", action="store_true", help="check inputs only; no PyTorch, no attacks")
    a = ap.parse_args()
    script = REPO / "smart_gym" / "code" / f"{a.evaluator}.py"
    cases = cases_from_source(script)
    recorded = json.loads((REPO / "experiments" / EVALUATORS[a.evaluator] / "evaluation_protocol.json").read_text())
    arch = "resnet18" if "resnet" in a.evaluator else "compact_cnn"
    problems = []
    for (lab, folder, s), (rec_lab, rec_hash) in zip(cases, recorded["checkpoint_sha256"].items()):
        ck = folder / "checkpoints" / f"{arch}_D{s}.pt"
        if lab != rec_lab:
            problems.append(f"case order differs from recorded protocol: {lab} vs {rec_lab}")
        if not ck.is_file():
            problems.append(f"missing checkpoint {ck.relative_to(REPO)} (download checkpoints.zip from the Release)")
        elif hashlib.sha256(ck.read_bytes()).hexdigest() != rec_hash:
            problems.append(f"checkpoint hash differs from the recorded evaluation: {ck.relative_to(REPO)}")
        print(f"{lab:24s} -> {ck.relative_to(REPO)}")
    if not a.data.is_file():
        problems.append(f"missing dataset {a.data}")
    elif hashlib.sha256(a.data.read_bytes()).hexdigest() != recorded["dataset_sha256"]:
        problems.append("dataset SHA-256 differs from the recorded evaluation")
    if problems:
        print("\n".join("PROBLEM: " + p for p in problems))
        sys.exit(1)
    if a.dry_run:
        print("Dry run OK: all inputs present and hashes match the recorded evaluation.")
        return
    spec = importlib.util.spec_from_file_location(a.evaluator, script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.SMART, mod.ORIGINAL, mod.COMPANION = REPO / "smart_gym", REPO, REPO / "code"
    mod.DATAFILE, mod.OUT = a.data.resolve(), a.out.resolve()
    mod.CASES = cases
    mod.main()


if __name__ == "__main__":
    main()
