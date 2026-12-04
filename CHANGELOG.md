# Changelog

All notable changes to this repository. Research evidence already committed is never edited; new results are added in new folders.

## IDA 2027 manuscript update (2026-12-04)

- Replace the main paper snapshot with the 12-page IDA submission, including the slim workflow illustration and its AI credit, corrected corresponding-author email, and explicit repository link in the conclusion.
- Include the matching Overleaf source, LNCS support files and all six figure assets. Retain the earlier technical report and bibliography as supplementary material.
- Update the reader links and build instructions, verify all 22 cited references against primary records, and refresh the package manifest. Recorded experiments and scientific computation are unchanged.

## 0.5.0-draft (2026-12-04)

### Added
- GitHub Release `multiseed-v1-artifacts`: all checkpoints (initial and every saved accepted checkpoint) and feedback tensors of the five-seed study, exported from CSC Roihu without retraining (262 checkpoints, 239 feedback files, 15 archives, none missing), with per-file and per-archive SHA-256 checksums; all 127 evaluated-checkpoint hashes match both evaluation protocols.
- `runner/export_release_artifacts.py` (packaging, hash checks against both evaluation protocols) and `runner/verify_release_artifacts.py` (download verification).

### Changed
- README, `experiments/README.md`, `docs/REPRODUCIBILITY.md` and `runner/README.md`: download, extraction, verification, contents and licensing of the new Release; replaces the note that these artifacts remain on Roihu.

## 0.4.0-draft (2026-11-05)

### Added
- `experiments/multiseed_v1/_evaluation_sessions`: test results (three-attack protocol) for every accepted checkpoint of the ten Guard-Aware (`apgd80_guard`) runs, 47 checkpoints, run on CSC Roihu with `evaluate.py --all-sessions`. Report only; selection unchanged.
- `runner/plot_trajectory.py`: per-session trajectory figure in the design of the pilot figure, used in the manuscript (`figures/trajectory_apgd80_guard_seed42.*`).
- `runner/check_session_eval.py`: verifies the per-session results against their files and the frozen evaluation (4,055 checks; 1 of 49,920 worst-case decisions differs, GPU non-determinism on ResNet-18).
- CI runs the new checker and redraws the trajectory figure pixel for pixel; `make verify-matrix` and `make matrix-figures` include them.

### Changed
- Removed references to an earlier research programme and its repository from the README, docs and the A4 report sources; this repository is self-contained. Recorded run paths in logs and configs are unchanged.

### Fixed
- Figure PDFs (`trajectory_apgd80_guard_seed42.pdf`, `gym_in_action_paper.pdf`) now embed TrueType (Type 42) fonts instead of Type 3 fonts, as required for Springer LNCS. PNG and SVG outputs are unchanged.
- `trajectory_apgd80_guard_seed42.*` now uses the same line width (0.9) and marker size (3.1) as the pilot attack-curve figure, so the two manuscript figures share one style. Data, colours and layout are unchanged.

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
