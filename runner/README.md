# Multi-seed experiment runner

Code for the controlled, multi-seed experiments of the paper. The archived single-seed scripts in [`../smart_gym/code`](../smart_gym/code) stay frozen as evidence for the runs in [`../experiments`](../experiments); new experiments use this runner.

| File | What it does |
|---|---|
| [`gym.py`](gym.py) | One Gym run: one model, one training seed, one experimental arm. Imports the Original Gym (`code/run_gym.py`) unchanged and overrides only the parts that differ between arms. |
| [`run_matrix.py`](run_matrix.py) | Runs every arm × model × seed, several in parallel on one GPU, resumable; then optionally the common test and the summary. |
| [`evaluate.py`](evaluate.py) | Frozen common test on all 624 test images with three attacks (APGD-CE multi-restart, the Original Gym's margin PGD, gradient-free Square). Saves per-image results. With `--all-sessions` it also tests every accepted checkpoint D1..Dk (report only; the selection is already fixed by validation). |
| [`aggregate.py`](aggregate.py) | Mean ± SD over seeds per arm, and paired comparisons between arms (same seed = same D0). |
| [`verify_matrix.py`](verify_matrix.py) | CPU, NumPy-only check of a finished results folder: recomputes every guard decision, accuracy, selection, controller choice, the per-image worst case and the summary tables from the saved logits. |
| [`plot_matrix.py`](plot_matrix.py) | Publication figures (PNG 300 dpi + SVG, deterministic) from a finished results folder into `<root>/figures/`. |
| [`plot_trajectory.py`](plot_trajectory.py) | Per-session trajectory of one run (clean fitting, validation and test BA with the guard floors; validation and test robust BA), in the design of the pilot figure `code/plot_gym.py`. |
| [`check_session_eval.py`](check_session_eval.py) | Checks an `evaluate.py --all-sessions` folder against its per-image files and against the frozen evaluation of the same study. |

## Experimental arms

Each arm differs from its comparison partner in exactly the factor the comparison names.

| Arm | Controller | Attack (feedback, validation) | Defender updates | Feedback | Answers |
|---|---|---|---|---|---|
| `original_gym` | PGD-20, ≥80% balanced | PGD | 40 @1e-4, retry 20 @5e-5 | adversarial | Reference: Original Gym (Emmerich) as published |
| `apgd80` | APGD-CE, ≥80% balanced | APGD-CE | same | adversarial | Effect of switching PGD → APGD-CE |
| `classaware` | APGD-CE, ≥75% per class and ≥80% balanced, selective retry | APGD-CE | same | adversarial | Smart Gym: effect of the class-aware rule (vs `apgd80`) |
| `classaware_guard` | class-aware | APGD-CE | + 10 @2.5e-5, + 5 @1e-5, from session 1 | adversarial | Guard-Aware Smart Gym: effect of extra retries (vs `classaware`) |
| `classaware_small` | class-aware | APGD-CE | a single 10 @2.5e-5, no retries | adversarial | Retries, or simply smaller updates? (vs `classaware_guard`) |
| `classaware_guard_clean` | class-aware | APGD-CE | as `classaware_guard` | **clean** images of the same sources | Adversarial feedback, or just more training? (vs `classaware_guard`) |
| `apgd80_guard` *(optional)* | APGD-CE, ≥80% balanced | APGD-CE | as `classaware_guard` | adversarial | Completes the 2×2 controller × schedule design |

All arms share the clean-accuracy guards (fitting BA drop ≤ 1 point, validation BA drop ≤ 2 points, both versus D0), validation-only checkpoint selection, up to 5 sessions, and the Original Gym's fixed data split. The extra retries are allowed from session 1 for both models; the archived CNN run (E05) allowed them from session 2.

## Seeds

`--seed` changes model initialisation, data order, dropout, attack starts and update sampling. The split is the same for every seed, so all arms and seeds are evaluated on identical cohorts, and runs with the same seed start from the identical D0. That makes comparisons paired. Default seeds: **42, 1, 2, 3, 4**. Seed 42 reproduces the archived runs (see below), which gives a built-in reproduction check: on the Roihu GH200, `original_gym` at seed 42 must equal E01 exactly, and `classaware_guard` ResNet-18 at seed 42 must equal E06.

## Equivalence with the archived scripts

At seed 42 every random stream of `gym.py` equals the archived scripts'. [`../tests/equivalence.py`](../tests/equivalence.py) runs an archived script and `gym.py` side by side on CPU, on a synthetic dataset with the real data's shapes, and compares every recorded number, logit array and checkpoint tensor. Results are in [`../tests/README.md`](../tests/README.md). On the Roihu GH200 with the real data, the runner at seed 42 reproduced archived runs E01 (711 values), E05 (1,898 values, with `--retries-from 2`) and E06 (2,527 values) with zero differences.

## Running on CSC Roihu

Use a GPU Jupyter session (or a terminal on a GPU node) with enough time requested; about 4–5 hours for the full matrix. The steps:

**1. Get the code** (first time). The repository is private, so create a read-only token on GitHub (Settings → Developer settings → Fine-grained tokens → only this repository, "Contents: Read-only", short expiry) and, in a Roihu terminal:
```sh
cd /scratch/project_2021781/adversarial-gym-research
git clone https://github.com/imAbdullah549/EVOLEARN-Adversarial-Gym.git gym-repo   # paste the token when asked for a password
cd gym-repo
```
Later updates: `git pull`.

**2. Environment.** The Roihu PyTorch environment already has PyTorch and NumPy. AutoAttack, at the exact commit used before:
```sh
pip install --user "autoattack @ git+https://github.com/fra31/auto-attack.git@a39220048b3c9f2cca9a4d3a54604793c68eca7e"
```

**3. Data.** Reuse the verified file from earlier runs:
```sh
DATA=<your-project-dir>/EVOLEARN-Adversarial-Gym/.reproduction/data/pneumoniamnist_128.npz
```

**4. Two-minute smoke test** (checks that everything works on the GPU; results are meaningless and go to a throw-away folder):
```sh
python runner/run_matrix.py --data $DATA --root /tmp/smoke --models compact_cnn --seeds 42 --max-sessions 1 --jobs 4 --smoke-test --evaluate
```

**5. The real experiment.** Run it in the background so it survives closing the browser; it resumes if interrupted (re-run the same command):
```sh
RESULTS=/scratch/project_2021781/adversarial-gym-research/multiseed_v1
nohup python runner/run_matrix.py --data $DATA --root $RESULTS --jobs 4 --evaluate > multiseed_v1.log 2>&1 &
python runner/run_matrix.py --root $RESULTS --status        # progress, any time
```

**6. Bring the results back.** When `--status` reports evaluation done and `$RESULTS/summary/summary.md` exists:
```sh
cd /scratch/project_2021781/adversarial-gym-research
tar czf multiseed_v1.tar.gz --exclude='*.pt' --exclude='feedback/*.npz' multiseed_v1
```
Download `multiseed_v1.tar.gz` (Jupyter file browser) for checking and adding to `experiments/`.

**7. Release the checkpoints and feedback tensors.** `python runner/export_release_artifacts.py --src $RESULTS --out <new folder>` hashes every checkpoint and feedback file, checks the hashes recorded in both evaluation protocols, lists anything missing and writes `.tar` archives (each below 2 GB) plus `ARTIFACTS_SHA256.txt`, `RELEASE_ASSETS_SHA256.txt` and `export_report.json`. Attach the archives and these files to a GitHub Release. For `multiseed_v1` this is Release [`multiseed-v1-artifacts`](https://github.com/imAbdullah549/Tradeoff-Adversarial-Gym/releases/tag/multiseed-v1-artifacts).

## Cost

From the archived Roihu runs: a 5-session Compact CNN run takes about 3.5 minutes on the GH200 and a ResNet-18 run about 10 minutes. The default matrix is 6 arms × 2 models × 5 seeds = 60 runs (roughly 1.5–2 hours with `--jobs 4`), plus the common test of 70 checkpoints (roughly 1.5–2 hours). Every run records wall-clock time and peak GPU memory in its `run_config.json`.

## Outputs

Each run folder has the same files as the archived runs (`sessions.csv`, `attempts.csv`, logits, `*_selection.json`, …) plus `run_config.json`: arm, every option, script SHA-256 hashes, git commit, environment and timing. `matrix_plan.json` fixes the plan and the code hashes; resuming with different code is refused, so results from different code versions never mix.

After a study has finished and been copied into `experiments/` (without checkpoints and feedback tensors), check and plot it on any CPU:

```sh
python runner/verify_matrix.py --root experiments/multiseed_v1
python runner/plot_matrix.py   --root experiments/multiseed_v1
```

The first completed study, `experiments/multiseed_v1`, is described in the [run registry](../experiments/README.md#multiseed_v1-five-seed-study).
