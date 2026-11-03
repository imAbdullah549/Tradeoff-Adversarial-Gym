# Trade-off Controlled Adversarial Gym for Binary Image Classification

**Abdullah Wasim, Bekir Afsar, Michael Emmerich**

This repository contains the [Technical Report (Draft)](Adversarial-Gym.pdf) in A4, 12-point article format, its LaTeX source, portable experiment scripts, and compact measured evidence. It complements [Explaining Adversarial Attacks in Binary Image Classification](https://github.com/emmerichmtm/AICCO/tree/main/EVOLEARN-Explaining-Adversarial-Attacks), part of the [AICCO project](https://github.com/emmerichmtm/AICCO/tree/main). Author details and the scientific draft remain subject to author review.

The adversary acts as a coach. Each session attacks **original clean fitting images**, retains examples that actually fool the current classifier, assigns their **original ground-truth labels**, and augments the defender's training collection. Previous attacks may be replayed during training, but are never the source of a new attack. A held-out control panel selects the weakest evaluated perturbation budget reaching 80% class-balanced attack success. Fixed clean-performance guards can reject an update and stop the run.

## Measured pilot

Both classifiers were newly trained on the fitting partition of PneumoniaMNIST+128. These weights differ from the earlier frozen-defender application study.

| Defender | Accepted coaching sessions | Selected checkpoint | Mean test robust balanced accuracy |
|---|---:|---|---:|
| Compact CNN | 2 | D2 | 36.67% → **50.06%** |
| ResNet-18 | 0 | D0 | 33.39% retained |

The robust mean uses exactly four budgets `{0.5, 1, 2, 4}/255` on all 624 test instances. CNN D2 loses 0.86 percentage points of fitting clean balanced accuracy and 0.68 points of test clean balanced accuracy. It retains 824 correctly labelled coach examples, giving 4,593 augmented training examples. CNN session 3 and both ResNet updates failed the fixed guards and were rolled back. Five accepted sessions were targeted but not attained; rejected attempts are reported.

This is a single-seed PGD pilot. It does not establish superiority over other adversarial training methods, clinical validity, certified robustness, a globally minimal attack, or a population co-evolutionary equilibrium. The supplied dataset lacks patient identifiers; exact-pixel grouping is not a patient-disjointness guarantee. The test set had already been used in earlier exploratory work. The separate `results/refinement/` evidence is an **earlier retrospective test sweep on different frozen checkpoints**, not a Gym training trajectory.

## Contents

- [SKILL.md](SKILL.md): project-specific agent workflow and scientific invariants.
- `main.tex`, `report_style.tex`, included `.tex` files, `references.bib`, and publication figures: manuscript source, with a draft title page and table of contents.
- `code/`: training, attack refinement, verification, summary, download and plotting scripts.
- `results/`: measured CSV/JSON evidence and compact logit arrays. Nested directories contain only one further level.
- `MANIFEST.json`: hashes of the actual committed files, historical source provenance, and explicitly excluded regeneratable artifacts.
- [REPRODUCIBILITY.md](REPRODUCIBILITY.md): CPU checks, GPU reruns, data download, plots and LaTeX build commands.

The dataset archive, model checkpoints, raw feedback image tensors, virtual environments, and generated reruns are excluded. They can be regenerated using the supplied protocol. The original full-artifact audit passed 1,599 checks; its saved report is historical evidence. The compact verifier states its narrower scope and does not pretend to inspect omitted tensors or rerun training.

## Quick inspection

From this folder, in Python 3.12:

```sh
python -m pip install -r requirements-evidence.txt
python code/verify_evidence.py
```

This checks the committed scores, logit-derived metrics, guards, source-label provenance, historical threshold results, and file hashes without downloading images or using a GPU. The shared model/PGD implementation is included as `code/run_study.py`. It is a byte-identical copy of the companion paper's script (line endings normalized for Git), so this repository runs on its own.
