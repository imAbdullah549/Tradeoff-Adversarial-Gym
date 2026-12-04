# Trade-off Controlled Adversarial Gym for Binary Image Classification

**Abdullah Wasim, Bekir Afsar, Michael Emmerich**
Faculty of Information Technology, University of Jyväskylä

[![Status](https://img.shields.io/badge/status-IDA%202027%20submission-blue)](paper/Adversarial-Gym.pdf)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12-informational)](docs/REPRODUCIBILITY.md)
[![Evidence check](https://img.shields.io/badge/evidence%20check-6%2C800%2B%20checks-success)](#quick-start-cpu-no-data-needed)

> An adversary can act as a **coach**: it supplies images that fool the classifier, labelled with their **original true labels**, and the classifier learns from them, without being allowed to lose its original task.

📄 **IDA 2027 submission (12 pages):** [Adversarial-Gym.pdf](paper/Adversarial-Gym.pdf) · **Current LaTeX source:** [main-ida-submission-ready.tex](paper/main-ida-submission-ready.tex)

**Supplementary material:** [five-seed results and plots](experiments/multiseed_v1/), [checkpoints and feedback tensors](https://github.com/imAbdullah549/Tradeoff-Adversarial-Gym/releases/tag/multiseed-v1-artifacts), and the [earlier technical report](paper/technical-report.pdf). [Reproduction and build instructions](docs/REPRODUCIBILITY.md).

> **Terminology in the paper:** a *session* here is an *iteration* in the paper; *Smart Gym* is the *class-aware controller*; *robust accuracy* means *robust balanced accuracy (BA)*.

---

## Final result

**Guard-Aware retries make the Gym keep learning.** When a defender update breaks the clean-accuracy guards, Guard-Aware retries it with smaller steps instead of stopping; the guards themselves are unchanged. Over 5 seeds it improves robustness in every seed, on both models:

| Robust test accuracy (%) | Before Gym (D0) | Original Gym | **APGD + Guard-Aware** |
|---|---:|---:|---:|
| Compact CNN | 33.3 | 42.3 | **44.3** |
| ResNet-18 | 32.2 | 40.2 | **57.8** |

<p align="center">
  <img src="experiments/multiseed_v1/figures/trajectory_apgd80_guard_seed42.png" width="760" alt="Clean and robust balanced accuracy across accepted Guard-Aware sessions for seed 42, for the compact CNN and ResNet-18">
</p>
<p align="center"><em>Guard-Aware sessions for seed 42. Top: clean balanced accuracy and the guard floors. Bottom: robust balanced accuracy on validation and test.</em></p>

- **Why the original Gym stops:** its full-size first update never passed the guards in any run, and every rejected update failed the 1-point training-accuracy guard. It therefore improves in session 1 at most (on ResNet-18, in only 2 of 5 seeds) and then stalls.
- **Guard-Aware keeps going:** it accepts 3.2 (CNN) and 4.2 (ResNet-18) of 5 sessions on average, against 1.0 and 0.4 for the original Gym, and the controller automatically raises the attack strength as the defender gets stronger.
- **The cost** is some clean accuracy: −0.9 points (CNN) and −3.6 points (ResNet-18), compared with the same APGD controller without retries.

*How to read the numbers:* robust accuracy is the balanced accuracy on all 624 test images under the strongest of three attacks (APGD-CE, margin PGD, Square), averaged over budgets 0.5–4/255 and over 5 seeds. In the figure, the validation curve uses the Gym's own, weaker attack, so it is higher than the test curve.

## Overview

Adversarial Gym is an iterative training loop with two separate controls:

1. **How hard to attack — the 80% controller.** On a held-out control panel, the controller picks the *weakest evaluated* perturbation budget that reaches 80% class-balanced attack success. This is an explicit preference point on the attacker's budget–success trade-off curve.
2. **How much original performance may be lost — clean-performance guards.** An update is accepted only if clean balanced accuracy stays within **1 point** on the original fitting set and **2 points** on validation, both measured against the *original* model. A failed update is rolled back and retried once at half strength; a second failure stops the run.

In each session, the current defender is attacked on original clean fitting images. Only attacks that actually flip a correct prediction become feedback, always with the original ground-truth label. All accepted feedback is kept, and earlier attacks are replayed during training but never re-attacked.

## All versions compared (5 seeds, 2 models, 8 arms)

Every arm changes **one** thing relative to its neighbour, and all arms with the same seed start from the identical untrained model D0, so differences are paired by seed. Test robustness is measured on all 624 test images under the strongest of three attacks per image (APGD-CE with 3 restarts, margin PGD-100, Square-1000) at budgets 0.5, 1, 2 and 4/255.

| Arm | What it changes | Compact CNN: clean / robust BA (%) | ResNet-18: clean / robust BA (%) |
|---|---|---:|---:|
| No Gym training (D0) | starting point | 83.9 / 33.3 | 83.6 / 32.2 |
| Original Gym (PGD) | the original method | 86.4 / 42.3 | 84.8 / 40.2 ± 10.4 |
| APGD | stronger attack (APGD-CE) | 86.5 / 42.4 | 85.9 / 44.0 ± 10.2 |
| APGD + Smart | + class-aware controller rule | 86.2 / 42.4 | 86.0 / 43.9 ± 10.1 |
| APGD + Smart + small steps | every update uses small fixed steps | 83.6 / 43.9 | 83.3 / 55.4 |
| APGD + Guard-Aware | + two gentler retries after a rejected update | 85.6 / 44.3 | 82.3 / **57.8** |
| APGD + Smart + Guard-Aware | both | 85.4 / **44.4** | 82.3 / 57.6 |
| Guard-Aware on clean images | control: same retry rule (class-aware), no adversarial images; clean updates always pass, so about 5× more accepted steps | 84.1 / 34.6 | 84.2 / 33.3 |

Mean over 5 seeds; ± SD is shown only where it exceeds 3 points (all values: [`by_arm.csv`](experiments/multiseed_v1/summary/by_arm.csv)).

**What the five seeds show**

- **The Gym works, but its guards make it unreliable on ResNet-18.** The original Gym accepts an update in only 2 of 5 ResNet-18 seeds; in the other 3 it keeps D0, hence the ±10-point spread.
- **Gentle retries fix this in every seed.** Compared with the same APGD controller without retries, Guard-Aware retries raise robust BA in 5 of 5 seeds on both models: +1.9 points on the CNN (95% bootstrap CI +1.0 to +2.8) and +13.8 on ResNet-18 (+6.0 to +21.6). The price is clean accuracy: −0.9 and −3.6 points.
- **The gain comes from the adversarial images.** The same retry rule on clean images gives almost no robustness (9.8 and 24.3 points less than with adversarial images, 5 of 5 seeds), even though it accepts about 5× more optimizer steps.
- **The class-aware rule and the attack type make no measurable difference** (all paired differences within 0.3 points, except APGD vs PGD on ResNet-18, where the difference comes from which seeds accept an update).
- **The gain is uneven across classes.** At 2/255, ResNet-18 with Guard-Aware keeps about 28% of Normal images correct but about 88% of Pneumonia images ([class figure](experiments/multiseed_v1/figures/classwise_2.png)).

Further figures, not used in the paper, are in [`experiments/multiseed_v1/figures/`](experiments/multiseed_v1/figures). Every number above is recomputed from the committed logits by `python runner/verify_matrix.py --root experiments/multiseed_v1` (about 14,000 checks, CPU, seconds), and the figures are regenerated and compared pixel by pixel on every push. Run details: [experiments/multiseed_v1](experiments/README.md#multiseed_v1-five-seed-study).

**Scope.** One dataset, two architectures, five seeds, a fixed attack suite; not a comparison with other adversarial-training methods, and not certified or clinical robustness.

## Original single-seed pilot (PneumoniaMNIST+ 128×128)

| Defender | Accepted sessions | Selected checkpoint | Mean test robust balanced accuracy | Clean test BA change |
|---|---:|:---:|---:|---:|
| Compact CNN | 2 | D2 | 36.67% → **50.06%** | −0.68 pp |
| ResNet-18 | 0 | D0 | 33.39% (baseline retained) | — |

- The robust mean uses the fixed budgets `{0.5, 1, 2, 4}/255` on all 624 test images.
- For the CNN, the controller's chosen budget rose from **2.25/255 → 3.25/255 → 3.75/255** as the defender improved, an automatic curriculum.
- CNN session 3 and both ResNet-18 attempts failed the guards and were rolled back. All rejected attempts are reported, not hidden.

<p align="center">
  <img src="paper/figures/gym_attack_curves.png" width="720" alt="Fresh test attacks against the baseline and accepted Gym sessions">
</p>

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

The multi-seed study above supersedes these single-seed comparisons.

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
| `make verify-matrix` | Recompute every result of the multi-seed study (`runner/verify_matrix.py`) |
| `make matrix-figures` | Regenerate the multi-seed figures into `.reproduction/multiseed_figures` |
| `make clean` | Remove LaTeX build files and `.reproduction/` |

Full GPU reruns, data download, figure regeneration and the LaTeX build are described in [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Repository layout

```
.
├── paper/                    IDA submission and retained supplementary report
│   ├── main.tex              Build entry point for the IDA submission
│   ├── main-ida-submission-ready.tex  Current Overleaf source
│   ├── technical-report.tex  Earlier supplementary report
│   ├── technical-report.pdf  Earlier compiled report
│   ├── sections/             Related work, Gym pilot, threshold refinement
│   ├── figures/              Publication figures (PNG + SVG) and generated session table
│   ├── references.bib
│   ├── report_style.tex      Title page and report typography
│   └── Adversarial-Gym.pdf   Submitted 12-page IDA 2027 snapshot
├── code/                     Gym runner, shared model/PGD code, verifiers, plotting, download
├── results/                  Recorded evidence of the original pilot: CSV/JSON summaries and compact logit arrays
├── smart_gym/                Smart and Guard-Aware extensions: executed code (byte-identical), verifier, launcher
├── runner/                   Multi-seed experiment runner, strong common test, cross-seed summary
├── tests/                    Equivalence test (runner = archived scripts) and end-to-end smoke test (CPU)
├── experiments/              Every CSC Roihu run, including multiseed_v1/: results, logits, logs, figures; registry in its README
├── docs/
│   ├── REPRODUCIBILITY.md    Full reproduction guide (CPU checks, GPU reruns, figures, LaTeX)
│   └── SKILL.md              Project workflow and scientific invariants
├── .github/workflows/        Automatic evidence check on every push
├── Makefile                  Shortcuts for verify / figures / paper / manifest
├── MANIFEST.json             SHA-256 hashes of every committed file
├── requirements-evidence.txt Pinned CPU stack (verification and figures)
├── requirements-gpu.txt      Pinned GPU stack (full reruns)
├── CHANGELOG.md
├── CITATION.cff
└── LICENSE
```

Excluded from git: the dataset archive (downloaded by `code/download_data.py`), virtual environments and reruns (written to the ignored `.reproduction/` folder). Model checkpoints and feedback tensors are attached to GitHub Releases, not stored in git:

- **Five-seed study** (`experiments/multiseed_v1/`, all 7 arms × 2 models × seeds 42, 1, 2, 3, 4): Release [`multiseed-v1-artifacts`](https://github.com/imAbdullah549/Tradeoff-Adversarial-Gym/releases/tag/multiseed-v1-artifacts). Every initial classifier (D0) and every saved accepted checkpoint, plus every saved feedback tensor; per-file and per-archive SHA-256 checksums are attached to the Release (`ARTIFACTS_SHA256.txt`, `RELEASE_ASSETS_SHA256.txt`). Download and verification steps: [experiments/README.md](experiments/README.md#downloading-the-checkpoints-and-feedback-tensors).
- **Earlier single-seed runs** (E01–E06, ≈0.8 GB): Release [`roihu-seed42-artifacts-v1`](https://github.com/imAbdullah549/Tradeoff-Adversarial-Gym/releases/tag/roihu-seed42-artifacts-v1); checksums in `experiments/ARTIFACTS_SHA256.txt`.

## Citation

If you use this work, please cite it as described in [CITATION.cff](CITATION.cff) (GitHub's **"Cite this repository"** button).

## License

Code is released under the [MIT License](LICENSE). The PneumoniaMNIST+ dataset is not included and remains under its own license from the MedMNIST authors. The feedback tensors attached to the Releases contain PneumoniaMNIST+ images and are redistributed under CC BY 4.0 with attribution to Yang et al. (MedMNIST+) and Kermany et al. (2018); see [experiments/README.md](experiments/README.md#downloading-the-checkpoints-and-feedback-tensors). The manuscript text and figures are a research draft by the authors.
