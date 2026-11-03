# Tests

Two CPU tests guard the multi-seed runner. Neither needs a GPU or the real dataset: [`make_synthetic_data.py`](make_synthetic_data.py) writes a synthetic stand-in with the real file's array names, shapes and class balance (noise with a class-dependent blob, not medical data). Both tests use a copy of `code/run_study.py` whose dataset checksum accepts that file. Nothing else in the copy changes.

```sh
python -m pip install -r tests/requirements-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

## Equivalence: `runner/gym.py` reproduces the archived scripts

```sh
python tests/make_synthetic_data.py --out .reproduction/synthetic.npz
python tests/equivalence.py all --data .reproduction/synthetic.npz --work .reproduction/equivalence
```

Each case runs an archived script and `runner/gym.py` with matching options at seed 42, in separate processes, and compares every shared column of every result CSV, every NPZ array (clean, validation and control logits, feedback tensors), every checkpoint tensor and the selection record. To keep CPU time reasonable, both sides get the same reduced budget grids and one coaching session; models, training, attacks, guards and seeds are unchanged.

| Case | Archived script | Runner options | Result (recorded 2026-11-03, CPU) |
|---|---|---|---|
| `original` | `code/run_gym.py` | `--controller pgd80 --attack pgd --schedule original` | **identical**: 300 values, 0 differences |
| `guard_aware_s1` | `smart_gym/code/run_gym_guard_aware_resnet_session1.py` (on the Compact CNN) | `--controller classaware --attack apgd --schedule guard_aware` | **identical**: 358 values, 0 differences |

Both cases exercised baseline training and checkpoint selection, the controller's coarse grid and midpoint search, feedback generation, every defender-update attempt with rollback (2 in `original`, 4 in `guard_aware_s1`) and the guard decisions. On the synthetic data every update was rejected by the guards, so the accepted-session path was not compared here. That path is exercised by the smoke test below, and checked on real data by the runner's seed-42 runs on Roihu, which must reproduce archived runs E01 and E06 exactly (see [`../runner/README.md`](../runner/README.md#seeds)).

The archived scripts require a GPU; the test runs them on CPU by answering their single start-up GPU check and moving their device to CPU. The original script also always trains both models and up to five sessions, so the test restricts it to the Compact CNN and one session (`range(1, 6)` → `range(1, 2)`) and skips its final test, which the runner never runs. These adjustments are test-only and touch no computation.

## Real-data reproduction on CSC Roihu

[`check_reproduction.py`](check_reproduction.py) compares a new runner run with an archived run: every shared CSV value, NPZ array, checkpoint tensor and the selection record. Run on the Roihu GH200 (PyTorch 2.13.0+cu130) at seed 42, with the real dataset, on 2026-11-03:

| Archived run | Runner arm | Result |
|---|---|---|
| E01 Original Gym, Compact CNN (1 accepted session, D1) | `original_gym` | **reproduced exactly**: 711 values, 0 differences |
| E05 Guard-Aware Smart Gym, Compact CNN (5 accepted sessions, retries from session 2, D5 selected) | `classaware_guard` with `--retries-from 2` | **reproduced exactly**: 1,898 values, 0 differences |
| E06 Guard-Aware Smart Gym, ResNet-18 (5 accepted sessions, retries from session 1, D4 selected) | `classaware_guard` | **reproduced exactly**: 2,527 values, 0 differences |

These close the gap left by the CPU test, and cover both models and both retry rules: the accepted-session path, the class-aware APGD controller over five sessions and the four-attempt retry chain all match the archived runs bit for bit on the original platform.

## Smoke: the whole pipeline end to end

```sh
python tests/smoke.py --work .reproduction/smoke
```

Runs `runner/run_matrix.py --smoke-test` (1 baseline epoch, tiny grids, 2 APGD steps, 1 session) for two arms × two seeds, then `runner/evaluate.py` and `runner/aggregate.py`, and checks every expected output and its consistency. It exercises accepted and rejected updates, the four-attempt retry chain, clean-feedback control, validation-based selection, the three-attack evaluation, per-image outputs, reuse of identical checkpoints and the summary tables. The numbers are meaningless. It runs on GitHub ([`.github/workflows/smoke.yml`](../.github/workflows/smoke.yml)) whenever runner, test or model code changes.
