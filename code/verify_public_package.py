"""Check that the public package contains reproducibility material, not manuscripts."""
from pathlib import Path
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    paths = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    problems = []
    legacy = ('evo' + 'learn', 'ai' + 'cco')
    for rel in filter(None, paths):
        p = ROOT / rel
        if not p.is_file():
            continue
        is_plot = rel.startswith(('figures/', 'experiments/multiseed_v1/figures/'))
        if p.parts[-2] == 'paper' or rel.startswith(('paper/', 'manuscript/')):
            problems.append('Manuscript directory: ' + rel)
        if p.suffix.lower() in {'.bib', '.cls', '.bst'}:
            problems.append('Manuscript support file: ' + rel)
        if p.suffix.lower() == '.pdf' and not is_plot:
            problems.append('PDF outside the plot directories: ' + rel)
        if p.suffix.lower() == '.tex' and rel != 'figures/pilot/gym_session_table.tex':
            problems.append('LaTeX source outside the generated table: ' + rel)
        if p.suffix.lower() not in {'.npz', '.png', '.pdf'}:
            text = p.read_bytes().decode('utf-8', errors='replace').lower()
            if any(word in text for word in legacy):
                problems.append('Legacy naming: ' + rel)
    provenance = json.loads((ROOT / 'docs/EXPORT_PROVENANCE.json').read_text())
    for item in provenance['files']:
        digest = hashlib.sha256((ROOT / item['path']).read_bytes()).hexdigest()
        if digest != item['export_sha256']:
            problems.append('Path-only export checksum mismatch: ' + item['path'])
    for problem in problems:
        print(problem)
    print(f'Public package: {len(problems)} problems; {len(provenance["files"])} path-only exports checked.')
    return bool(problems)


if __name__ == '__main__':
    raise SystemExit(main())
