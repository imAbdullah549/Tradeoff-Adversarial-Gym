# Experiments run on CSC Roihu

This folder holds every experiment run on the CSC Roihu supercomputer for the Adversarial Gym paper. It contains the unchanged Original Gym (Emmerich), re-run on new hardware, and two experimental extensions by Abdullah Wasim:

| Method | What changes | Code | Status in this paper |
|---|---|---|---|
| **Original Gym** (Emmerich) | — reference method | [`code/run_gym.py`](../code/run_gym.py) | Reference; never modified |
| **Smart Gym** | PGD-20 replaced by APGD-CE for budget control, feedback and validation; controller additionally requires ≥75% attack success **in each class** | [`smart_gym/code/run_gym_smart.py`](../smart_gym/code/run_gym_smart.py) | Experimental extension |
| **Guard-Aware Smart Gym** | Smart Gym plus two gentler defender-update retries (10 steps at 2.5e-5, then 5 steps at 1e-5) after the original two attempts fail. Clean-accuracy guards unchanged | [`smart_gym/code/run_gym_guard_aware.py`](../smart_gym/code/run_gym_guard_aware.py) | Experimental extension |

Every result here is a **single-seed (42) exploratory run**. Nothing in this folder establishes statistical significance or superiority over other adversarial-training methods; see [Limitations](#limitations).

## Run registry

All runs: dataset PneumoniaMNIST+ 128×128 (SHA-256 `a03c2ece…`), seed 42, NVIDIA GH200 120GB (aarch64), Python 3.12.14, PyTorch 2.13.0+cu130, NumPy 2.5.2. "Script" is the SHA-256 prefix recorded in each run's `protocol.json`; `python smart_gym/verify_experiments.py` checks it against the committed code.

### Training runs

| ID | Folder | Method | Script | Model | Sessions accepted / target | Selected | Validation robust BA* | Controller budgets (×1/255) |
|---|---|---|---|---|---:|:---:|---:|---|
| E01 | [`original_gym_reproduction_seed42`](original_gym_reproduction_seed42) | Original Gym | `d0517cee` | Compact CNN | 1 / 5 | D1 | 59.08% | 2.25 |
| E01 | (same run) | Original Gym | `d0517cee` | ResNet-18 | 0 / 5 | D0 | 45.97% | — |
| E02 | [`smart_gym_compact_seed42_full`](smart_gym_compact_seed42_full) | Smart | `80aeff28` | Compact CNN | 1 / 5 | D1 | 57.65% | 2.5 |
| E03 | [`smart_gym_resnet18_seed42_full`](smart_gym_resnet18_seed42_full) | Smart | `80aeff28` | ResNet-18 | 0 / 5 | D0 | 44.84% | — |
| E04 | [`smart_gym_guard_aware_compact_seed42`](smart_gym_guard_aware_compact_seed42) | Guard-Aware (retries from session 2) | `a7223dcc` | Compact CNN | 3 / 3 | D3 | 60.46% | 2.5, 3.5, 3.5 |
| E05 | [`smart_gym_guard_aware_compact_5sessions_seed42`](smart_gym_guard_aware_compact_5sessions_seed42) | Guard-Aware (retries from session 2) | `a7223dcc` | Compact CNN | 5 / 5 | D5 | 62.05% | 2.5, 3.5, 3.5, 3.5, 3.75 |
| E06 | [`guard_aware_resnet18_S1_5sessions_seed42`](guard_aware_resnet18_S1_5sessions_seed42) | Guard-Aware (**retries from session 1**) | `a91ab3e2` | ResNet-18 | 5 / 5 | D4 | 74.03% | 2, 3, 4, 5, 5.5 |

\* Mean full-validation robust balanced accuracy over {0.5, 1, 2, 4}/255. **Not comparable across methods**: the Original Gym measures it with PGD-20, Smart and Guard-Aware runs with APGD-CE-40 (the same D0 scores 48.71% vs 47.48%). Use the common test below for comparisons.

E04 is a shorter run of the same configuration as E05; its D1–D3 checkpoints are bit-identical to E05's, so it is kept as a determinism check and is otherwise superseded. Final test evaluation was skipped inside all Smart and Guard-Aware runs (`--skip-final-test`); their test numbers come only from the common evaluations below.

### Evaluation runs (official test set, 624 images, no training)

| ID | Folder | Evaluator | Script | Models compared |
|---|---|---|---|---|
| T01 | [`shared_apgd_comparison_seed42`](shared_apgd_comparison_seed42) | `compare_independent_apgd_fixed.py` | `201c117d` | Original D1 vs Smart D1 (CNN); ResNet-18 D0 |
| T02 | [`common_apgd_original_smart_guardD5_seed42`](common_apgd_original_smart_guardD5_seed42) | `compare_guardD5_common_apgd.py` | `5144ddf0` | Original D1, Smart D1, Guard-Aware D5 (CNN) |
| T03 | [`common_apgd_resnet_originalD0_guardD4_seed42`](common_apgd_resnet_originalD0_guardD4_seed42) | `compare_resnet_D0_D4_common_apgd.py` | `0a37b254` | ResNet-18 D0 vs Guard-Aware D4 |
| C01 | [`smart_controller_seed42`](smart_controller_seed42) | `run_smart_controller.py` | `cd9c555c` | Controller-only diagnostic on a D0 baseline (no training) |

Common protocol for T01–T03: APGD-CE, 40 iterations, 1 restart, batch 32, budgets {0, 1, 2, 4}/255, attack seed schedule from 20261028. Each `evaluation_protocol.json` records the SHA-256 of every evaluated checkpoint, all of which match the release artifacts. T01 and T02 report identical numbers for the two models they share, which confirms that the evaluator is deterministic.

## Verified results

Every number below is recomputed from the committed files by `python smart_gym/verify_experiments.py`.

**Compact CNN, common APGD-CE test (T02)**: balanced accuracy, %

| Model | Sessions | Clean | 1/255 | 2/255 | 4/255 | Mean robust | Normal / Pneumonia at 2/255 |
|---|---:|---:|---:|---:|---:|---:|---|
| Original D1 (E01) | 1 | 86.54 | 65.38 | 35.34 | 0.00 | 33.58 | 22.22 / 48.46 |
| Smart D1 (E02) | 1 | 85.60 | 64.44 | 36.45 | 0.00 | 33.63 | 21.37 / 51.54 |
| Guard-Aware D5 (E05) | 5 | 84.15 | 68.25 | 44.36 | 2.22 | 38.28 | 26.92 / 61.79 |

**ResNet-18, common APGD-CE test (T03)**: balanced accuracy, %

| Model | Sessions | Clean | 1/255 | 2/255 | 4/255 | Mean robust | Normal / Pneumonia at 2/255 |
|---|---:|---:|---:|---:|---:|---:|---|
| D0 (E01; Original and Smart Gym accept no update) | 0 | 85.30 | 58.59 | 13.16 | 0.00 | 23.92 | 1.71 / 24.62 |
| Guard-Aware D4 (E06) | 4 | 85.51 | 72.61 | 59.27 | 28.21 | 53.36 | 31.62 / 86.92 |

How to read these results:
- Smart D1 and Original D1 are indistinguishable on the common test; the class-aware controller selects a different budget but shows no defender benefit here.
- Guard-Aware models had more accepted sessions, more feedback and more optimizer steps than their comparators. The tables therefore do **not** isolate the effect of the retry mechanism.
- ResNet-18 sessions 1–4 were each accepted on retry attempt 3 (10 steps at lr 2.5e-5) and session 5 on attempt 4 (5 steps at 1e-5): 45 accepted optimizer steps in total. A fixed small-step schedule without retries is the necessary control. It was run in [multiseed_v1](#multiseed_v1-five-seed-study).
- The Normal–Pneumonia robustness gap at 2/255 **widens** (CNN 26.2 → 34.9 points; ResNet-18 22.9 → 55.3 points), despite the per-class controller target.

## multiseed_v1: five-seed study

Folder: [`multiseed_v1`](multiseed_v1). Code: [`runner/`](../runner/README.md) at commit `66effdf` (recorded in `matrix_plan.json`, no uncommitted changes). Seeds 42, 1, 2, 3, 4; models Compact CNN and ResNet-18; up to 5 sessions per run; 7 Gym arms plus the shared untrained D0, 70 training runs and 80 evaluated checkpoints in total.

This study answers the two open points above: it repeats every comparison over five seeds, and it includes the fixed small-step control (`classaware_small`) and a clean-image control (`classaware_guard_clean`) with the same update schedule as Guard-Aware.

| Arm (folder) | Attack and controller | Update schedule | Feedback |
|---|---|---|---|
| `original_gym` | PGD-20, 80% balanced | original (40 @ 1e-4, then 20 @ 5e-5) | adversarial |
| `apgd80` | APGD-CE, 80% balanced | original | adversarial |
| `classaware` | APGD-CE, 80% balanced and ≥75% per class | original | adversarial |
| `classaware_small` | as `classaware` | one 10-step update @ 2.5e-5, no retry | adversarial |
| `apgd80_guard` | as `apgd80` | original, then 10 @ 2.5e-5 and 5 @ 1e-5 | adversarial |
| `classaware_guard` | as `classaware` | as `apgd80_guard` | adversarial |
| `classaware_guard_clean` | as `classaware` | as `apgd80_guard` | clean images (control) |

Test protocol (`_evaluation/evaluation_protocol.json`): all 624 test images, budgets 0.5, 1, 2, 4/255; an image counts as robust only if it is correct under every attack (APGD-CE 100 iterations × 3 restarts, margin PGD-100, Square-1000). Each evaluated checkpoint is identified by its SHA-256; identical D0 checkpoints are evaluated once.

What is in git: every run's per-session JSON/CSV records, clean logits for every attempt, logs, per-image test results (`_evaluation/per_image/*.npz`), the summary tables (`summary/`) and the figures (`figures/`). What is not: model checkpoints and feedback tensors. They are attached to the GitHub Release [`multiseed-v1-artifacts`](https://github.com/imAbdullah549/Tradeoff-Adversarial-Gym/releases/tag/multiseed-v1-artifacts) (see below) together with SHA-256 checksums of every file; the hashes of all evaluated checkpoints are also recorded in `_evaluation/` and `_evaluation_sessions/evaluation_protocol.json`.

### Downloading the checkpoints and feedback tensors

**What is included.** For all 70 runs (7 arms × 2 models × seeds 42, 1, 2, 3, 4): the initial classifier `checkpoints/<model>_D0.pt` and every saved accepted checkpoint `<model>_D1.pt` … `<model>_D<k>.pt` (262 checkpoints), and every saved feedback tensor `feedback/<model>_session<s>.npz` (239 files; arrays `attacked`, `shown_to_defender`, `labels`, `official_train_indices`, `original_clean_uint8`, `clean_predictions`, `attacked_predictions`). The files are the original Roihu outputs, exported without retraining and with the original `<arm>/<model>/seed<k>/` structure. Any file that could not be recovered is listed in the Release notes. The runs' JSON/CSV records, logits and per-image test results are already in git.

**Download and extract.** The Release has one archive per arm and model (`multiseed_v1_<arm>_<model>.tar`, uncompressed because the files are already compressed; split into `_part1`, `_part2` … where needed to stay below 2 GB), plus `RELEASE_ASSETS_SHA256.txt` (archive checksums) and `ARTIFACTS_SHA256.txt` (per-file checksums). Archive members are stored as `experiments/multiseed_v1/...`, so extract them **at the repository root**:

```sh
gh release download multiseed-v1-artifacts --repo imAbdullah549/Tradeoff-Adversarial-Gym --dir .reproduction/release
(cd .reproduction/release && awk '{print $1"  "$3}' RELEASE_ASSETS_SHA256.txt | sha256sum -c -)   # archive checksums
for f in .reproduction/release/multiseed_v1_*.tar; do tar -xf "$f"; done
```

(Without the GitHub CLI, download the assets from the [Release page](https://github.com/imAbdullah549/Tradeoff-Adversarial-Gym/releases/tag/multiseed-v1-artifacts).) Extracted files are ignored by git.

**Verify.**

```sh
grep -v '^#' .reproduction/release/ARTIFACTS_SHA256.txt | awk '{print $1"  "$3}' | sha256sum -c --quiet - && echo "all 501 files OK"
python runner/verify_release_artifacts.py --root experiments/multiseed_v1 --manifest .reproduction/release/ARTIFACTS_SHA256.txt --assets .reproduction/release
python runner/verify_matrix.py           --root experiments/multiseed_v1
python runner/check_session_eval.py      --root experiments/multiseed_v1
```

`verify_release_artifacts.py` checks every file's size and SHA-256 against `ARTIFACTS_SHA256.txt`, the archives against `RELEASE_ASSETS_SHA256.txt`, that every expected checkpoint and feedback file of every committed run is present, and that each checkpoint evaluated in `_evaluation/` and `_evaluation_sessions/` has exactly the recorded hash (all 127 match). The archives were produced on CSC Roihu with [`runner/export_release_artifacts.py`](../runner/export_release_artifacts.py); a fresh download, extraction and the commands above were tested on 2026-12-03 (all 501 files OK; `verify_matrix.py`: 0 failures; `check_session_eval.py`: 0 problems, with the known 1/49,920 worst-case difference). No expected file is missing.

**Licences and attribution.** Checkpoints are released under the repository's MIT License. The feedback tensors (`feedback/*_session*.npz`) contain perturbed (or, for `classaware_guard_clean`, unmodified) PneumoniaMNIST+ images and are redistributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): MedMNIST+ / PneumoniaMNIST+ by Yang et al. ([Zenodo 10519652](https://zenodo.org/records/10519652)), derived from the chest radiographs of Kermany et al., *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification*, Mendeley Data (2018), CC BY 4.0. Changes: images were resized by MedMNIST+ and adversarially perturbed by the Gym. Research use only; not for clinical use.

Two kinds of robustness number appear in this folder. `sessions.csv` and `attempts.csv` hold **validation** robustness under the Gym's own attack, used during training and for checkpoint selection. `_evaluation/` and `summary/` hold the **final test** robustness under the stronger three-attack protocol above; these are the reported results. Validation values are therefore higher than test values.

Seed 42 reproduces the earlier single-seed Guard-Aware runs exactly: `classaware_guard` selects D5 with 62.05% validation robust BA on the Compact CNN (E05) and D4 with 74.03% on ResNet-18 (E06). The other four seeds reach 55–62% (CNN) and 71–74% (ResNet-18), so the five-seed mean is the figure to cite.

**Per-session test evaluation** (`_evaluation_sessions/`, added 2026-11-05). For the manuscript's trajectory figure, every accepted checkpoint of the ten `apgd80_guard` runs (D0 to the last accepted session, 47 checkpoints) was also tested with the same three-attack protocol (`runner/evaluate.py --all-sessions`, same GPU type, NVIDIA GH200, and the same software). The checkpoint selection was fixed by validation before this run; these results are reported only. Checkpoints tested in both folders have identical hashes and identical clean predictions; the worst-case decision differs for 1 of 49,920 image-budget pairs (ResNet-18 seed 1, D0: 30.43% vs 30.48% robust BA), because GPU gradient computations for ResNet-18 are not bitwise repeatable. In all ten runs, test robust BA rises with every accepted session. Figure: [`figures/trajectory_apgd80_guard_seed42.png`](multiseed_v1/figures/trajectory_apgd80_guard_seed42.png) (seed 42, the pilot seed).

Check and redraw everything from the committed files (CPU, no data):

```sh
python runner/verify_matrix.py --root experiments/multiseed_v1     # guards, selections, controller choices, worst case, summary tables
python runner/aggregate.py     --root experiments/multiseed_v1     # rebuild summary/
python runner/plot_matrix.py   --root experiments/multiseed_v1     # rebuild figures/
python runner/check_session_eval.py --root experiments/multiseed_v1 # per-session test results
python runner/plot_trajectory.py --root experiments/multiseed_v1   # per-session trajectory figure
```

The results and figures are summarised in the [main README](../README.md#final-result).

## Reproducing

From the repository root:

```sh
# 1. Check every recorded number from committed files (CPU, seconds, NumPy only)
python smart_gym/verify_experiments.py

# 2. Optional: download checkpoints.zip, feedback_tensors_compact_cnn.zip and feedback_tensors_resnet18.zip from the GitHub Release,
#    unzip all three at the repository root (files land in experiments/*/), then
python smart_gym/verify_experiments.py --artifacts

# 3. Dataset (checksum-verified)
python code/download_data.py --out .reproduction/data/pneumoniamnist_128.npz

# 4. GPU environment (versions recorded on Roihu)
python -m pip install -r smart_gym/requirements-roihu.txt --extra-index-url https://download.pytorch.org/whl/cu130
```

Re-run the frozen common tests on the released checkpoints (GPU; writes to a new folder, never over recorded results):

```sh
python smart_gym/reproduce_common_eval.py compare_guardD5_common_apgd      --data .reproduction/data/pneumoniamnist_128.npz --out .reproduction/T02
python smart_gym/reproduce_common_eval.py compare_resnet_D0_D4_common_apgd --data .reproduction/data/pneumoniamnist_128.npz --out .reproduction/T03
```

Re-run training. These are the exact arguments used on Roihu (taken from the [session notebook](provenance/roihu_session_notebook.ipynb)), with paths made repository-relative. `D=.reproduction/data/pneumoniamnist_128.npz`; every output folder must be new.

| ID | Command |
|---|---|
| E01 | `python code/run_gym.py --original-study code --data $D --out .reproduction/E01 --scratch .reproduction/E01-scratch` |
| E02 | `python smart_gym/code/run_gym_smart.py --original-study code --data $D --out .reproduction/E02 --scratch .reproduction/E02-scratch --models compact_cnn --max-sessions 5 --skip-final-test` |
| E03 | as E02 with `--models resnet18` |
| E04 | `python smart_gym/code/run_gym_guard_aware.py --original-study code --data $D --out .reproduction/E04 --scratch .reproduction/E04-scratch --models compact_cnn --max-sessions 3 --guard-aware-retries --later-feedback-steps 40 --skip-final-test` (arguments reconstructed from its `protocol.json`; the command is not in the notebook) |
| E05 | as E04 with `--max-sessions 5` |
| E06 | `python smart_gym/code/run_gym_guard_aware_resnet_session1.py --original-study code --data $D --out .reproduction/E06 --scratch .reproduction/E06-scratch --models resnet18 --max-sessions 5 --guard-aware-retries --apgd-steps 40 --later-feedback-steps 40 --skip-final-test` |

Downloading the Release into a fresh clone and running `python smart_gym/verify_experiments.py --artifacts` has been tested: all 1,168 checks pass.

The final step of [`smart_gym/reproduce_common_eval.py`](../smart_gym/reproduce_common_eval.py) (launching the GPU attacks) has not yet been executed outside Roihu; its input resolution and checkpoint-hash checks are tested.

## Reproducibility across platforms

On the same platform the pipeline is deterministic: every run's D0 is bit-identical (CNN `de8747ee…`, ResNet-18 `d64cc1e3…`), Smart D1 is bit-identical across E02, E04 and E05, and the common evaluator reproduces its own numbers exactly.

Across platforms it is **not** bit-reproducible. The original pilot run (RTX 3060 laptop, x86, PyTorch 2.5.1, NumPy 1.26.4; [`../results`](../results)) and E01 run identical code (`d0517cee`) on the same data and split. The normalisation constant computed from the split differs in the 16th decimal place, and the resulting baseline differs slightly (fitting BA 97.60% vs 97.75%). That moved the fixed guard floor, and session 2's retry passed on the RTX 3060 (96.74% ≥ 96.60%) but failed on the GH200 (96.68% < 96.75%, by 0.07 points). The original run therefore reached D2, and E01 reached D1. Accepted-session counts are sensitive to numerical noise near the guard floor, so method comparisons require multiple seeds.

## Provenance notes

- **Scientific code is preserved.** Legacy directory labels in archived paths and help text have been replaced with neutral names. `docs/EXPORT_PROVENANCE.json` records original and exported hashes; protocol hashes remain the original execution identities. The portable evaluator redirects archived paths to the current checkout.
- **Edits made in the notebook before runs**, all reproduced exactly by the committed files:
  - `compare_guardD5_common_apgd.py` had its Original D1 path corrected in place before T02 ran.
  - `run_gym_guard_aware_resnet_session1.py` was generated from `run_gym_guard_aware.py` by four text replacements (`session >= 2` → `session >= 1` plus metadata).
  - `compare_resnet_D0_D4_common_apgd.py` was generated from `compare_guardD5_common_apgd.py` by text replacement (cases, architecture, attack-seed offset +100000).
- **AutoAttack**: the copy vendored on Roihu is the unmodified upstream commit `a39220048b3c` (checked file by file); it is pinned in [`smart_gym/requirements-roihu.txt`](../smart_gym/requirements-roihu.txt) instead of being committed.
- **Not recorded by the scripts.** Training `protocol.json` files record the main script hash but not those of `smart_attack.py`, `smart_controller.py` or AutoAttack. Evaluators record checkpoint and dataset hashes but not their own script hash. Those files are unchanged on Roihu, so provenance is reconstructable, but future runs should record them.
- **Common-test per-image results** were not saved, only summary CSVs. Paired per-image statistics require re-running T02/T03, which is deterministic.
- **Runs that cannot be re-executed from this repository alone.**
  - T01's evaluator (`compare_independent_apgd_fixed.py`) expects the original CSC folder layout. Its numbers for Original D1 and Smart D1 are reproduced exactly by T02, which can be re-run here.
  - C01 needs the development baseline `baseline_seed42`, which was not exported.
  - Both remain fully checkable from their committed outputs.
- **Copied metadata in `protocol.json`.** The `study` field of every Smart and Guard-Aware run reads "executed single-seed Adversarial Gym pilot", text inherited from the Original Gym runner. These runs are not Original Gym runs; the `attack`, `retry`, `guard_aware_retries` and script-hash fields identify the method correctly. Evidence files are never edited, so the label is corrected only here.
- **Not exported**: `baseline_seed42`, `apgd_smoke_seed42` and `smart_gym_pilot_seed42` (development runs that feed no reported result). `smart_configs/experiment.json` is a stale planning file and is omitted. T01 and C01 come from the first evidence export; they were not part of the second export.
- **The original pilot's RTX 3060 checkpoints do not exist**, so the archived original D2 cannot be re-evaluated under the common test. Comparisons use E01.

## Limitations

1. **Single seed.** Given the platform sensitivity above, no difference in accepted sessions or robustness is established until it is repeated across seeds.
2. **Confounded comparisons.** Guard-Aware vs Original differs in attack (APGD vs PGD), controller, number of accepted sessions, feedback volume and optimizer steps. Smart vs Original differs in both attack and controller.
3. **Retry rule differs by model.** E05 (CNN) allows extra retries from session 2; E06 (ResNet-18) from session 1.
4. **Validation reuse.** Guards are checked on the validation set at every attempt (15–16 evaluations per run), and checkpoint selection also uses validation. E06 selected D4 over D5 by 0.01 points. Validation scores are therefore optimistic; claims rest on the common test.
5. **Runs end at the guard floor.** E05 D5 is 0.03 points above the fitting-BA floor; E06 D5 is 0.02 points above the validation floor.
6. **Test set previously examined** during exploration; it is not a pristine held-out set. Evaluation protocols must stay frozen.
7. **Evaluation attack strength.** Single-restart APGD-CE-40. AutoAttack's APGD-DLR is undefined for a single binary logit, so stronger final evaluation needs multi-restart APGD-CE, margin-based PGD and a gradient-free attack.
8. **Class disparity.** The robustness gains are concentrated in the Pneumonia class (see the tables above).

## Folder contents

Each training run contains `protocol.json` (settings, script and data hashes, environment), `split.json`, `sessions.csv` (accepted checkpoints), `attempts.csv` (every update attempt and guard decision), `control_queries.csv` and, for Smart runs, `smart_control/` (controller traces), `feedback_sessions.csv` and `feedback/*_history_D*.json` (source index and true label of every feedback example), `validation_curves.csv`, `clean_logits/` and `validation_logits/` (NPZ logits for every attempt), `*_selection.json`, `costs.json` and `COMPLETE.json`. [`logs/`](logs) holds console logs and [`provenance/`](provenance) holds the Roihu session notebook, package list and export inventory. Checkpoints (`checkpoints/*.pt`) and feedback image tensors (`feedback/*_session*.npz`) of these single-seed runs are in the GitHub Release [`roihu-seed42-artifacts-v1`](https://github.com/imAbdullah549/Tradeoff-Adversarial-Gym/releases/tag/roihu-seed42-artifacts-v1); those of `multiseed_v1/` are in [`multiseed-v1-artifacts`](https://github.com/imAbdullah549/Tradeoff-Adversarial-Gym/releases/tag/multiseed-v1-artifacts). The single-seed files are listed with SHA-256 checksums in [`ARTIFACTS_SHA256.txt`](ARTIFACTS_SHA256.txt).
