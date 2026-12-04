# Reproducing the Adversarial Gym paper

Run the commands below from the repository root. The [Makefile](../Makefile) wraps the most common ones (`make verify`, `make figures`, `make paper`); every command is also given here in full so it works without `make`, for example on Windows. They use portable relative paths. `.reproduction/` is ignored by Git and holds downloads, checkpoints, raw tensors and reruns; it is not part of the shallow committed directory layout. Use a new output directory for each scientific rerun. No training command is needed to inspect the committed evidence or build the existing manuscript.

## 1. Environment and compact evidence

The recorded experiment used Python 3.12.14, PyTorch 2.5.1+cu121, torchvision 0.20.1+cu121, NumPy 1.26.4, and an NVIDIA RTX3060 Laptop GPU with 6GB memory. The requirement files pin the measured numerical/plotting stack. Python's standard library handles downloads. Install into a virtual environment of your choice:

```sh
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in PowerShell, or `source .venv/bin/activate` in a POSIX shell. Then:

```sh
python -m pip install -r requirements-evidence.txt
python code/verify_evidence.py
python code/summarize_results.py --out results --destination .reproduction/summary
```

`verify_evidence.py` reconciles committed clean/attack logits, full-cohort balanced accuracy, conditional attack success and denominators, accepted/rejected guards, validation-only checkpoint selection, corrected-label source provenance, and historical refinement scores. Once present, `MANIFEST.json` also checks actual file bytes. It requires neither images nor weights. It cannot independently inspect excluded attack tensors, repeat optimizer updates, or prove patient independence. The `results/verification.json` and `results/implementation_verification.json` files record **earlier checks of the full local artifacts**, not fresh verification of this reduced package. The summaries command above writes a separate derived copy, preserving measured evidence.

## 2. Download the official dataset

```sh
python code/download_data.py --out .reproduction/data/pneumoniamnist_128.npz
```

The downloader uses the [official Zenodo MedMNIST+ release](https://zenodo.org/records/10519652), checks MD5 `05b46931834c231683c68f40c47b2971`, and verifies an existing archive before reuse. Data ownership/licensing remains with its source. Dataset metadata and the label mapping are recorded in `results/dataset_provenance.json`; class 0 is normal and class 1 pneumonia.

## 3. Regenerate the actual Gym run

Install the measured CUDA12.1 PyTorch wheels alongside the other pins:

```sh
python -m pip install -r requirements-gpu.txt --extra-index-url https://download.pytorch.org/whl/cu121
python code/run_gym.py --original-study code --data .reproduction/data/pneumoniamnist_128.npz --out .reproduction/gym --scratch .reproduction/gym-scratch
python code/verify_gym.py --data .reproduction/data/pneumoniamnist_128.npz --out .reproduction/gym
python code/verify_gym_outputs.py --data .reproduction/data/pneumoniamnist_128.npz --out .reproduction/gym
python code/summarize_results.py --out .reproduction/gym
```

The runner imports `BinaryModel`, PGD and data helpers from the bundled `code/run_study.py` (shared with the companion paper), trains **new** baselines, and regenerates all omitted Gym checkpoints and feedback tensors. The full verifiers are intended for this complete rerun directory, not the compact `results/` directory. Default source-script arguments point to the packaged runner and sibling model implementation. The independent verifier permits an exact LF/CRLF-only source normalization when comparing a historical recorded source hash; algorithm changes are not silently accepted.

The protocol is written before training. Official training images are split by exact pixel-hash groups into fitting T=3,769 and held-out P=939, with a fixed balanced 256-image control panel inside P. Normalization uses T only. Eight validation duplicates of the official training set are excluded, leaving 516 validation images. The official 624 test instances, including three exact duplicate instances, are retained.

Each baseline has ten epochs, seed42, AdamW, cosine learning-rate schedule and class-weighted BCE, selected by clean validation balanced accuracy. Coaching uses PGD20 with zero/random starts and retained feasible candidates, a coarse budget grid plus three midpoints, and a balanced pool of 512 currently clean-correct **original T images**. Only actual flips are added, with their immutable original labels. All accepted feedback remains in the augmented pool. Gym batches mix balanced clean/current/history examples and use unweighted BCE. Forty update steps are proposed; a rejected update is rolled back with optimizer state and retried for twenty steps at half learning rate. Fixed guards allow at most a one-point T BA loss and two-point validation BA loss relative to D0. If the retry fails, that model stops. The five-session target is not permission to relax a guard.

Both trajectories and validation-based checkpoint choices are frozen before final test sweeps. Primary robust BA uses complete fixed cohorts; conditional ASR also records its eligible counts. The reported robust mean uses `{0.5,1,2,4}/255`; the additional test point `8/255` is not included in that mean. The measured run took approximately17minutes. GPU/runtime differences can change floating-point results; identical numbers across arbitrary hardware are not guaranteed. Training and attack costs are reported separately.

## 4. Regenerate figures

The following CPU commands read compact measured evidence and write figures to a disposable directory:

```sh
python code/plot_gym.py --study results --out .reproduction/figures
python code/plot_refinement.py --data results/refinement --coarse results/refinement/original_pareto_fronts.csv --out .reproduction/figures
```

To regenerate figures from a new Gym run, replace `--study results` with `--study .reproduction/gym`. The plotting script writes its derived `analysis_summary.csv` to the output directory along with the figures. Input evidence is unchanged. The PNG/SVG files in `paper/figures/` are the publication copies. With the pinned plotting stack, regenerating from `results/` reproduces them pixel-identically (SVG files differ only in random internal element IDs). To intentionally update them, rerun with `--out paper/figures` after reviewing the scientific changes.

`paper/figures/pneumonia_regional_shap.png` is reused with provenance from the **earlier frozen-defender study**, not a cross-round Gym explanation. Its medical training, attacks, exact-region SHAP and plotting commands belong to that earlier study and are not part of this repository. Regenerate that study before replacing the borrowed figure. This pilot does not claim new cross-round SHAP computation.

## 5. Optional: reproduce the earlier threshold illustration

This is a separate historical experiment, using the earlier models trained on all official training images. It is a retrospective adaptive test sweep, not the Gym control policy and not a certified minimum. First regenerate the frozen medical study with the bundled `code/run_study.py`, then the five midpoint queries:

```sh
python code/run_study.py --data .reproduction/data/pneumoniamnist_128.npz --out .reproduction/frozen-medical --phase all --epochs 10 --seed 42 --steps 20
python code/refine_threshold.py --study-dir .reproduction/frozen-medical --data .reproduction/data/pneumoniamnist_128.npz --out .reproduction/refinement
python code/verify_refinement.py --study-dir .reproduction/frozen-medical --out .reproduction/refinement
python code/plot_refinement.py --data .reproduction/refinement --coarse .reproduction/frozen-medical/pareto_fronts.csv --out .reproduction/refinement-figures
```

The refinement script expects the recorded 534-case common clean-correct cohort (149 normal,385 pneumonia), reproduces the original grid, and explicitly fails if this fixed protocol is not reproduced. Changed training outcomes need a separately declared experiment, not relabelling as reproduction. Full verification uses regenerated selected attack tensors and optional CPU checkpoint forwards. The committed compact verifier instead recomputes historical scores from the included 11,232 per-image query rows. `execution_audit.json` separately records the earlier debugging overhead; the private traceback and raw selected tensors are excluded.

## 6. Build the manuscript

The current manuscript is the **12-page IDA 2027 submission** in Springer LNCS format. Its editable source is [`paper/main-ida-submission-ready.tex`](../paper/main-ida-submission-ready.tex); `paper/main.tex` is a small build entry point. The reviewed PDF [`paper/Adversarial-Gym.pdf`](../paper/Adversarial-Gym.pdf) is the Overleaf export used for submission. The source retains `\michael{new text}{old text}` revision history and prints the new text in the submission version.

The LNCS class and bibliography style are included as `llncs.cls` and `splncs04.bst`, with the Springer readme. A normal TeX distribution also needs `amsmath`, `amssymb`, `graphicx`, `booktabs`, `tabularx`, `algorithm`, `algpseudocode`, `xurl`, `microtype`, `hyperref` and `xcolor`. From the repository root:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error -cd paper/main.tex
```

This produces `paper/main.pdf`. Confirm 12 pages, resolved references and readable plots before replacing the submitted snapshot. For Overleaf, upload `paper/` and select `main-ida-submission-ready.tex`. All required images are included. The workflow illustration is AI-generated (Codex Astra), as disclosed in its caption and the paper's assistance statement.

The earlier A4 technical report remains available as [`technical-report.pdf`](../paper/technical-report.pdf). Its source is `technical-report.tex`, with `technical-report-references.bib`, `report_style.tex`, `sections/` and `figures/`. To rebuild it, use `latexmk -pdf -interaction=nonstopmode -halt-on-error -cd paper/technical-report.tex`; it requires the original `article`/`plainurl` setup and report-style packages. Its measured evidence is unchanged.

The 22 references cited by the IDA submission were checked against publisher, proceedings, dataset and author records on 4 December 2026; sources and scope are listed in [`REFERENCE_AUDIT.csv`](REFERENCE_AUDIT.csv).

## Provenance and package scope

`MANIFEST.json` hashes the normalized committed copies and explicitly separates them from historical execution hashes in protocol/audit JSON files. Full old manifests referring to excluded artifacts are not used as the committed-folder manifest. Saved historical audit hashes, including provenance CSV hashes, may differ from Git-normalized text bytes; they describe the original execution snapshot. The current manifest describes this package.

Data images, checkpoints, raw coach tensors, old selected-refinement tensors, environments and caches are excluded because they are large or reproducible inputs/intermediates. All required computation code is supplied. The original pilot (`code/`, `results/`, `paper/`) needs no private absolute paths, and its committed files stay at most three directory levels below the repository root. The CSC Roihu extension evidence in `experiments/` keeps the exact folder structure the runs produced (up to four levels), and the scripts in `smart_gym/code/` keep the absolute CSC paths they were executed with; [`smart_gym/reproduce_common_eval.py`](../smart_gym/reproduce_common_eval.py) redirects those paths without editing the scripts. Full reruns belong in the ignored directory or another user-chosen location, not in the compact evidence tree.

## 7. CSC Roihu extension experiments

Two GPU environments are recorded, one per platform. Use the one matching the experiment you re-run:

| Experiments | Platform recorded | Requirements file |
|---|---|---|
| Original pilot (`results/`) | RTX 3060 laptop, x86, CUDA 12.1 | [`requirements-gpu.txt`](../requirements-gpu.txt) (PyTorch 2.5.1) |
| Roihu runs (`experiments/`) | NVIDIA GH200, aarch64, CUDA 13.0 | [`smart_gym/requirements-roihu.txt`](../smart_gym/requirements-roihu.txt) (PyTorch 2.13.0, AutoAttack pinned) |
| Checks and figures only (no GPU) | any | [`requirements-evidence.txt`](../requirements-evidence.txt) |

Results are bit-identical only on the recorded platform; on other hardware expect small numerical differences, which can change guard decisions near their thresholds.

The Smart and Guard-Aware Gym experiments have their own registry, exact commands, platform notes and limitations in [`experiments/README.md`](../experiments/README.md). In brief:

```sh
python smart_gym/verify_experiments.py              # recompute every recorded result (CPU, NumPy only)
python smart_gym/verify_experiments.py --artifacts  # after unzipping the Release's checkpoints.zip, feedback_tensors_compact_cnn.zip and feedback_tensors_resnet18.zip
python smart_gym/reproduce_common_eval.py compare_guardD5_common_apgd --data .reproduction/data/pneumoniamnist_128.npz --out .reproduction/T02
```

Their GPU stack is pinned separately in [`smart_gym/requirements-roihu.txt`](../smart_gym/requirements-roihu.txt). Results are bit-identical only on the recorded platform (GH200, PyTorch 2.13.0+cu130).

## 8. Multi-seed experiments

New experiments use [`runner/`](../runner/README.md), which runs every experimental arm × model × seed (several in parallel on one GPU, resumable), evaluates the selected checkpoints with a stronger common test that saves per-image results, and summarises across seeds with paired comparisons. Step-by-step instructions for CSC Roihu are in the runner README.

**Checkpoints and feedback tensors of the five-seed study.** All initial classifiers, every saved accepted checkpoint (262 `.pt` files) and every saved feedback tensor (239 `.npz` files) of `experiments/multiseed_v1/` are attached to the GitHub Release [`multiseed-v1-artifacts`](https://github.com/imAbdullah549/Tradeoff-Adversarial-Gym/releases/tag/multiseed-v1-artifacts) as `.tar` archives that extract at the repository root into `experiments/multiseed_v1/<arm>/<model>/seed<k>/`. Download, extraction, licensing (feedback images: CC BY 4.0, PneumoniaMNIST+/Kermany et al.) and the full list of contents are in [`experiments/README.md`](../experiments/README.md#downloading-the-checkpoints-and-feedback-tensors). After extracting:

```sh
python runner/verify_release_artifacts.py --root experiments/multiseed_v1 --manifest .reproduction/release/ARTIFACTS_SHA256.txt --assets .reproduction/release  # sizes, SHA-256, evaluated-checkpoint hashes
python runner/verify_matrix.py           --root experiments/multiseed_v1
python runner/check_session_eval.py      --root experiments/multiseed_v1
```

Two CPU tests guard the code:

```sh
python -m pip install -r tests/requirements-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
python tests/smoke.py --work .reproduction/smoke                       # whole pipeline on synthetic data
python tests/make_synthetic_data.py --out .reproduction/synthetic.npz
python tests/equivalence.py all --data .reproduction/synthetic.npz --work .reproduction/equivalence   # runner == archived scripts
```

The smoke test also runs on GitHub whenever runner, test or model code changes.

The completed five-seed study is committed in `experiments/multiseed_v1` (all records, logits and per-image test results; checkpoints and feedback tensors stay on CSC Roihu). It is checked and its figures redrawn without data or a GPU:

```sh
python runner/verify_matrix.py --root experiments/multiseed_v1                               # ~14,000 checks, seconds
python runner/plot_matrix.py   --root experiments/multiseed_v1 --out .reproduction/multiseed_figures
```

Both run on GitHub for every push; the redrawn figures must match the committed ones pixel for pixel.
