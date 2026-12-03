"""Export the multiseed_v1 checkpoints and feedback tensors for GitHub Release multiseed-v1-artifacts.

Run on CSC Roihu on 2026-12-03 exactly as follows (the file below is the code that was run):

    python3 runner/export_release_artifacts.py --src /scratch/project_2021781/adversarial-gym-research/multiseed_v1 \
        --out /scratch/project_2021781/release_multiseed_v1

It derives the expected files from each run's records (checkpoints <model>_D0..D<accepted>.pt from
COMPLETE.json, feedback <model>_session<s>.npz from feedback_sessions.csv), hashes every file, checks
every checkpoint hash in _evaluation/ and _evaluation_sessions/evaluation_protocol.json, and packs the
files unchanged into .tar archives below 2 GB whose members are stored as experiments/multiseed_v1/...
Result on 2026-12-03: expected 501, found 501, missing 0, extra 0; protocol hash checks 127, problems 0.
"""
from pathlib import Path
import argparse, csv, hashlib, json, sys, tarfile
REL = Path("experiments/multiseed_v1")
def sha256(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()
def runs(root):
    for cfg in sorted(root.glob("*/*/seed*/run_config.json")):
        if not cfg.parent.parts[-3].startswith("_"):
            yield cfg.parent
def expected(root):
    out = []
    for run in runs(root):
        m = json.loads((run / "run_config.json").read_text())["model"]
        acc = int(json.loads((run / "COMPLETE.json").read_text())["accepted_sessions"])
        rel = run.relative_to(root)
        out += [rel / "checkpoints" / f"{m}_D{k}.pt" for k in range(acc + 1)]
        fs = run / "feedback_sessions.csv"
        if fs.exists():
            with open(fs, newline="", encoding="utf-8") as f:
                out += [rel / "feedback" / f"{m}_session{r['session']}.npz" for r in csv.DictReader(f)]
    return out
def protocol_items(root):
    items = []
    for folder in ("_evaluation", "_evaluation_sessions"):
        for lab, info in json.loads((root / folder / "evaluation_protocol.json").read_text())["checkpoints"].items():
            parts = Path(info["path"]).parts
            items.append((folder, lab, Path(*parts[parts.index("multiseed_v1") + 1:]), info["sha256"]))
    return items
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-gb", type=float, default=1.8)
    ap.add_argument("--no-archives", action="store_true")
    a = ap.parse_args()
    src, out = a.src.resolve(), a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    exp = expected(src)
    found = [r for r in exp if (src / r).is_file()]
    missing = [r for r in exp if not (src / r).is_file()]
    known = set(exp)
    extra = sorted(p.relative_to(src) for pat in ("*/*/seed*/checkpoints/*.pt", "*/*/seed*/feedback/*.npz")
                   for p in src.glob(pat) if p.relative_to(src) not in known)
    files = sorted(found + extra)
    print(f"expected {len(exp)}, found {len(found)}, missing {len(missing)}, extra {len(extra)}", flush=True)
    man = {}
    for i, rel in enumerate(files, 1):
        man[rel] = (sha256(src / rel), (src / rel).stat().st_size)
        if i % 50 == 0 or i == len(files): print(f"  hashed {i}/{len(files)}", flush=True)
    hdr = ["# SHA-256 of the multiseed_v1 checkpoints and feedback tensors (not stored in git).",
           "# Release: multiseed-v1-artifacts. Extract the archives at the repository root.",
           "# Format: sha256  size_bytes  path (relative to repository root)"]
    (out / "ARTIFACTS_SHA256.txt").write_text("\n".join(hdr + [f"{h}  {s}  {(REL / r).as_posix()}" for r, (h, s) in sorted(man.items())]) + "\n")
    items = protocol_items(src); problems = []
    for folder, lab, rel, h in items:
        if rel not in man: problems.append(f"{folder} {lab}: {rel} not found")
        elif man[rel][0] != h: problems.append(f"{folder} {lab}: {rel} hash differs from protocol")
    print(f"protocol hash checks: {len(items)}, problems: {len(problems)}", flush=True)
    assets = []
    if not a.no_archives:
        groups = {}
        for r in files: groups.setdefault((r.parts[0], r.parts[1]), {}).setdefault(r.parts[2], []).append(r)
        for (arm, model), seeds in sorted(groups.items()):
            parts, cur, size = [], [], 0
            for seed in sorted(seeds, key=lambda s: int(s[4:])):
                s = sum(man[r][1] for r in seeds[seed])
                if cur and size + s > a.max_gb * 1e9: parts.append(cur); cur, size = [], 0
                cur += seeds[seed]; size += s
            parts.append(cur)
            for j, mem in enumerate(parts, 1):
                name = f"multiseed_v1_{arm}_{model}" + (f"_part{j}" if len(parts) > 1 else "") + ".tar"
                with tarfile.open(out / name, "w") as tar:
                    for r in mem: tar.add(src / r, arcname=(REL / r).as_posix(), recursive=False)
                assets.append(name); print(f"  wrote {name} ({len(mem)} files)", flush=True)
        (out / "RELEASE_ASSETS_SHA256.txt").write_text("".join(f"{sha256(out / n)}  {(out / n).stat().st_size}  {n}\n" for n in assets))
    rep = {"expected": len(exp), "found": len(found), "missing": [str(r) for r in missing], "extra": [str(r) for r in extra],
           "protocol_checks": len(items), "protocol_problems": problems, "archives": assets,
           "checkpoints": sum(r.suffix == ".pt" for r in files), "feedback_files": sum(r.suffix == ".npz" for r in files),
           "total_bytes": sum(s for _, s in man.values())}
    (out / "export_report.json").write_text(json.dumps(rep, indent=2))
    for r in missing: print("MISSING", r)
    for p in problems: print("PROBLEM", p)
    print("DONE. Report:", out / "export_report.json")
main()
