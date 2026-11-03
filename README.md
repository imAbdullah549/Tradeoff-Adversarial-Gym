# Trade-off Controlled Adversarial Gym for Binary Image Classification

**Abdullah Wasim, Bekir Afsar, Michael Emmerich**
Faculty of Information Technology, University of Jyväskylä

[![Status](https://img.shields.io/badge/status-research%20draft-orange)](paper/Adversarial-Gym.pdf)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12-informational)](docs/REPRODUCIBILITY.md)
[![Evidence check](https://img.shields.io/badge/evidence%20check-3%2C900%2B%20checks-success)](#quick-start-cpu-no-data-needed)

> An adversary can act as a **coach**: it supplies images that fool the classifier, labelled with their **original true labels**, and the classifier learns from them, without being allowed to lose its original task.

📄 **Paper draft:** [Adversarial-Gym.pdf](paper/Adversarial-Gym.pdf) · 🔁 **Reproduce:** [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)

---

## Overview

Adversarial Gym is an iterative training loop with two separate controls:

1. **How hard to attack — the 80% controller.** On a held-out control panel, the controller picks the *weakest evaluated* perturbation budget that reaches 80% class-balanced attack success. This is an explicit preference point on the attacker's budget–success trade-off curve.
2. **How much original performance may be lost — clean-performance guards.** An update is accepted only if clean balanced accuracy stays within **1 point** on the original fitting set and **2 points** on validation, both measured against the *original* model. A failed update is rolled back and retried once at half strength; a second failure stops the run.

In each session, the current defender is attacked on original clean fitting images. Only attacks that actually flip a correct prediction become feedback, always with the original ground-truth label. All accepted feedback is kept, and earlier attacks are replayed during training but never re-attacked.

<p align="center">
  <img src="paper/figures/gym_attack_curves.png" width="720" alt="Fresh test attacks against the baseline and accepted Gym sessions">
</p>

## Key results (single-seed pilot, PneumoniaMNIST+ 128×128)

| Defender | Accepted sessions | Selected checkpoint | Mean test robust balanced accuracy | Clean test BA change |
|---|---:|:---:|---:|---:|
| Compact CNN | 2 | D2 | 36.67% → **50.06%** | −0.68 pp |
| ResNet-18 | 0 | D0 | 33.39% (baseline retained) | — |

- The robust mean uses the fixed budgets `{0.5, 1, 2, 4}/255` on all 624 test images.
- For the CNN, the controller's chosen budget rose from **2.25/255 → 3.25/255 → 3.75/255** as the defender improved, an automatic curriculum.
- CNN session 3 and both ResNet-18 attempts failed the guards and were rolled back. All rejected attempts are reported, not hidden.

**Scope.** This is a one-seed PGD pilot. It does not establish superiority over other adversarial-training methods, clinical validity, certified robustness, a globally minimal attack, or a co-evolutionary equilibrium. The dataset has no patient identifiers, so exact-pixel grouping does not guarantee patient-disjoint splits, and the test set was used in earlier exploratory work. The `results/refinement/` evidence is an earlier retrospective test sweep on different frozen checkpoints, not a Gym training run.

## Extensions run on CSC Roihu (experimental)

Two extensions were developed and run on the CSC Roihu supercomputer (NVIDIA GH200). They are **separate experimental treatments**, not changes to the method above:

- **Smart Gym**: APGD-CE attacks plus a class-aware controller that requires ≥75% attack success in *each* class as well as ≥80% balanced.
- **Guard-Aware Smart Gym**: two gentler defender-update retries after the original two fail; the clean-accuracy guards are unchanged.

| Common APGD-CE test (seed 42) | Clean BA | Mean robust BA (1, 2, 4/255) |
|---|---:|---:|
| Compact CNN, Original Gym D1 (reproduced on Roihu) | 86.54% | 33.58% |
| Compact CNN, Smart Gym D1 | 85.60% | 33.63% |
| Compact CNN, Guard-Aware D5 | 84.15% | 38.28% |
| ResNet-18 D0 (Original Gym accepts no update) | 85.30% | 23.92% |
| ResNet-18, Guard-Aware D4 | 85.51% | 53.36% |

These are single-seed results. The comparisons are confounded (sessions, feedback volume, optimizer steps, attack type), and the robustness gain is concentrated in the Pneumonia class. Read the run registry, provenance notes and limitations in [experiments/README.md](experiments/README.md) before citing them. The same code re-run on Roihu reaches 1 accepted CNN session instead of the 2 recorded above, because a guard decision flips by 0.07 points across hardware ([details](experiments/README.md#reproducibility-across-platforms)).

### Next: multi-seed experiments

The single-seed results above are being repeated as a controlled multi-seed study with [`runner/`](runner/README.md): seven arms that each change one factor (attack type, class-aware controller, extra retries, fixed small updates, clean-feedback control), two models, five seeds, and a stronger common test with per-image results. At seed 42 the runner reproduces the archived scripts exactly; see [tests/README.md](tests/README.md).

## Quick start (CPU, no data needed)

With Python 3.12:

```sh
python -m pip install -r requirements-evidence.txt
python code/verify_evidence.py
```

This reconciles every committed score, logit-derived metric, guard decision, feedback-label provenance record and file hash, without downloading images or using a GPU. The same check runs automatically on GitHub for every push.

If you have `make`, the common tasks are one command each:

| Command | What it does |
|---|---|
| `make verify` | Install the pinned CPU stack and run the evidence check |
| `make figures` | Regenerate all figures from `results/` into `.reproduction/figures` (pixel-identical to `paper/figures/`) |
| `make paper` | Build `paper/main.pdf` with `latexmk` |
| `make manifest` | Re-hash committed files into `MANIFEST.json`, then re-verify |
| `make verify-experiments` | Recompute every Roihu experiment result from committed files (`smart_gym/verify_experiments.py`) |
| `make clean` | Remove LaTeX build files and `.reproduction/` |
 Full GPU reruns, data download, figure regeneration and the LaTeX build are described in [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Repository layout

```
.
├── paper/                    Manuscript (LaTeX) and compiled draft
│   ├── main.tex              Entry point
│   ├── sections/             Related work, Gym pilot, threshold refinement
│   ├── figures/              Publication figures (PNG + SVG) and generated session table
│   ├── references.bib
│   ├── report_style.tex      Title page and report typography
│   └── Adversarial-Gym.pdf   Reviewed compiled snapshot
├── code/                     Gym runner, shared model/PGD code, verifiers, plotting, download
├── results/                  Recorded evidence of the original pilot: CSV/JSON summaries and compact logit arrays
├── smart_gym/                Smart and Guard-Aware extensions: executed code (byte-identical), verifier, launcher
├── runner/                   Multi-seed experiment runner, strong common test, cross-seed summary
├── tests/                    Equivalence test (runner = archived scripts) and end-to-end smoke test (CPU)
├── experiments/              Every CSC Roihu run: results, logits, logs, provenance; run registry in its README
├── docs/
│   ├── REPRODUCIBILITY.md    Full reproduction guide (CPU checks, GPU reruns, figures, LaTeX)
│   └── SKILL.md              Project workflow and scientific invariants
├── .github/workflows/        Automatic evidence check on every push
├── Makefile                  Shortcuts for verify / figures / paper / manifest
├── MANIFEST.json             SHA-256 hashes of every committed file
├── requirements-evidence.txt Pinned CPU stack (verification and figures)
├── requirements-gpu.txt      Pinned GPU stack (full reruns)
├── CITATION.cff
└── LICENSE
```

Excluded from git: the dataset archive (downloaded by `code/download_data.py`), virtual environments and reruns (written to the ignored `.reproduction/` folder). The Roihu model checkpoints and feedback tensors (≈0.8 GB) are attached to the GitHub Release and listed with SHA-256 checksums in `experiments/ARTIFACTS_SHA256.txt`.

## Related work in the AICCO programme

This project is part of **AICCO** (Adversarial Image Classification Co-Evolutionary Optimizer), which frames adversarial robustness as a multi-objective, co-evolutionary problem. The Gym is a working single-attacker, single-defender instance of that idea. The companion project, *Explaining Adversarial Attacks in Binary Image Classification*, studies frozen defenders, strength–success fronts and regional SHAP explanations. `code/run_study.py` is a byte-identical copy of its shared model/PGD script, so this repository runs on its own.

## Citation

If you use this work, please cite it as described in [CITATION.cff](CITATION.cff) (GitHub's **"Cite this repository"** button).

## License

Code is released under the [MIT License](LICENSE). The PneumoniaMNIST+ dataset is not included and remains under its own license from the MedMNIST authors. The manuscript text and figures are a research draft by the authors.
