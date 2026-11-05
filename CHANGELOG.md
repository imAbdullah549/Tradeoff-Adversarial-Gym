# Changelog

All notable changes to this repository. Research evidence already committed is never edited; new results are added in new folders.

## 0.3.2-draft (2026-11-05)

### Added
- `runner/evaluate.py --all-sessions`: also evaluates every accepted checkpoint D1..Dk on the test set, for per-session test curves as in the pilot. Written to a separate output folder; the validation-based selection and the existing results are unchanged. The protocol file records the checkpoint scope.

## 0.3.1-draft (2026-11-04)

### Added
- `gym_in_action_paper.pdf`: the same figure at LNCS text width without a title, as used in the manuscript (`plot_matrix.py` writes it alongside the web figure).

### Fixed
- README: Guard-Aware accepts 3.2 (CNN) and 4.2 (ResNet-18) of 5 sessions on average, not all 5.

## 0.3.0-draft (2026-11-04)

### Added
- `gym_in_action` figure: robustness after each Gym session (validation) and the attack strength chosen per session, with the final strong-test result, for the original Gym, fixed small steps and Guard-Aware.
- README "Final result" section at the top: the headline table, the new figure, why the original Gym stops, and how to read validation vs test numbers.
- Run registry: validation vs test numbers explained; exact reproduction of the seed-42 Guard-Aware runs noted.

### Changed
- README: the multi-seed section is now "All versions compared". D0 CNN robust accuracy is shown as 33.3 (exact mean 33.25), matching the figures.

## 0.2.0-draft (2026-11-04)

### Added
- `experiments/multiseed_v1`: the five-seed study (seeds 42, 1, 2, 3, 4; Compact CNN and ResNet-18; 7 Gym arms plus D0; 70 runs, 80 evaluated checkpoints), run on CSC Roihu with `runner/` at commit `66effdf`. Includes all run records, logits, logs, per-image test results, summary tables and figures; checkpoints and feedback tensors stay on Roihu.
- `runner/verify_matrix.py`: CPU, NumPy-only verifier for a finished multi-seed folder (about 14,000 checks on `multiseed_v1`).
- `runner/plot_matrix.py`: deterministic publication figures (robustness per arm, paired effects, clean–robust trade-off, budget curves, per-class robustness).
- Two paired comparisons in `runner/aggregate.py`: class-aware rule with retries (`classaware_guard` vs `apgd80_guard`) and fixed small steps (`classaware_small` vs `classaware`).
- CI: the multi-seed verifier runs on every push, and the figures are redrawn and compared pixel for pixel with the committed copies.
- `make verify-matrix` and `make matrix-figures`.
- README: main results section with the multi-seed table and figures.

## 0.1.0-draft (2026-11-03)

### Added
- Multi-seed experiment runner (`runner/`), strong common test with per-image results, CPU equivalence and smoke tests (PR #3).
- Real-data reproductions of E01, E05 and E06 on CSC Roihu, matching the archived runs exactly.
- CSC Roihu Smart and Guard-Aware Gym experiments with a CPU verifier and release artifacts `roihu-seed42-artifacts-v1` (PR #1, #2).
- Repository structure (`paper/`, `code/`, `results/`, `docs/`), evidence verifier, `MANIFEST.json`, CI and citation metadata.
