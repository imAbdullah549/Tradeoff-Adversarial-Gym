"""Verify the downloaded multiseed_v1 checkpoints and feedback tensors (CPU, standard library + NumPy).

Download the assets of GitHub Release multiseed-v1-artifacts into .reproduction/release/, extract the
.tar archives at the repository root, then:

    python runner/verify_release_artifacts.py --root experiments/multiseed_v1 \
        --manifest .reproduction/release/ARTIFACTS_SHA256.txt --assets .reproduction/release

Add --manifest-only to check only the manifest against the committed records (no artifacts read).

Checks: every file in the manifest exists with the listed size and SHA-256; every checkpoint in
_evaluation/ and _evaluation_sessions/evaluation_protocol.json is listed with the same hash; every
expected checkpoint (D0..D<accepted>) and feedback file of every committed run is listed; every
feedback .npz opens and holds the arrays the Gym writes; with --assets, every archive matches
RELEASE_ASSETS_SHA256.txt.
"""
from pathlib import Path
import argparse, csv, hashlib, json, sys

REPO = Path(__file__).resolve().parents[1]


def sha256(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def read_manifest(p):
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            h, s, path = line.split(None, 2)
            out[path.strip()] = (h, int(s))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=None, help="default: <root>/ARTIFACTS_SHA256.txt")
    ap.add_argument("--manifest-only", action="store_true", help="check the manifest against the records; do not read artifacts")
    ap.add_argument("--assets", type=Path, default=None, help="folder with the downloaded archives")
    ap.add_argument("--assets-manifest", type=Path, default=None)
    a = ap.parse_args()
    root = a.root.resolve()
    rel_root = root.relative_to(REPO) if root.is_relative_to(REPO) else Path("experiments/multiseed_v1")
    man = read_manifest(a.manifest or root / "ARTIFACTS_SHA256.txt")
    fails, n = [], 0

    def check(cond, msg):
        nonlocal n
        n += 1
        if not cond:
            fails.append(msg)

    def key(rel):
        return (rel_root / rel).as_posix()

    # every expected artifact of every committed run is listed
    for cfg in sorted(root.glob("*/*/seed*/run_config.json")):
        run = cfg.parent
        m = json.loads(cfg.read_text())["model"]
        acc = int(json.loads((run / "COMPLETE.json").read_text())["accepted_sessions"])
        rel = run.relative_to(root)
        for k in range(acc + 1):
            check(key(rel / "checkpoints" / f"{m}_D{k}.pt") in man, f"{rel}: {m}_D{k}.pt not in manifest")
        fs = run / "feedback_sessions.csv"
        if fs.exists():
            with open(fs, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    check(key(rel / "feedback" / f"{m}_session{r['session']}.npz") in man,
                          f"{rel}: {m}_session{r['session']}.npz not in manifest")

    # evaluated checkpoint hashes match the manifest
    for folder in ("_evaluation", "_evaluation_sessions"):
        for lab, info in json.loads((root / folder / "evaluation_protocol.json").read_text())["checkpoints"].items():
            parts = Path(info["path"]).parts
            k = key(Path(*parts[parts.index("multiseed_v1") + 1:]))
            check(k in man and man[k][0] == info["sha256"], f"{folder} {lab}: hash in manifest differs from protocol")

    if not a.manifest_only:
        import numpy as np
        for path, (h, s) in man.items():
            p = REPO / path if not Path(path).is_absolute() else Path(path)
            if not p.is_file():
                check(False, f"missing file {path}")
                continue
            check(p.stat().st_size == s, f"{path}: size {p.stat().st_size} != {s}")
            check(sha256(p) == h, f"{path}: SHA-256 differs")
            if p.suffix == ".npz":
                with np.load(p) as z:
                    check({"attacked", "shown_to_defender"} <= set(z.files), f"{path}: unexpected arrays {z.files}")

    if a.assets:
        am = read_manifest(a.assets_manifest or a.assets / "RELEASE_ASSETS_SHA256.txt")
        for name, (h, s) in am.items():
            p = a.assets / name
            check(p.is_file() and p.stat().st_size == s and sha256(p) == h, f"archive {name}: missing, wrong size or hash")

    print(f"{n} checks, {len(fails)} failures, {len(man)} artifacts listed")
    for f in fails[:50]:
        print("FAIL", f)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
