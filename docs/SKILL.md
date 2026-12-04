---
name: tradeoff-adversarial-gym
description: Maintain, reproduce, or extend the Trade-off Controlled Adversarial Gym implementation and its recorded experiments. Use for true-label adversarial coaching, repeated defender updates, attack-strength control, clean-performance guards and session curves.
---

# Trade-off Controlled Adversarial Gym

Run all commands from the repository root (the parent of this `docs/` folder). The shared model/PGD code is bundled as `code/run_study.py`, copied from the companion explanation project.

## Read the relevant project records

Start with [README.md](../README.md) and the relevant section of [REPRODUCIBILITY.md](REPRODUCIBILITY.md). For protocol reproduction, consult [results/protocol.json](../results/protocol.json) and [results/split.json](../results/split.json). Use [results/sessions.csv](../results/sessions.csv), [results/attempts.csv](../results/attempts.csv), and [results/feedback_provenance.csv](../results/feedback_provenance.csv) for session claims, including failures.

This is a public reproducibility repository. Keep manuscript PDFs, LaTeX sources, bibliographies and publisher templates outside it. Generated pilot plots and the session table belong in `figures/pilot/`; multi-seed plots belong in `experiments/multiseed_v1/figures/`.

## Keep coaching labels and source images correct

- Generate each attack from an original labelled fitting image. Require that the current defender gets the clean source correct and the attacked image wrong before it becomes successful coaching feedback.
- Feed `(attacked_image, original_true_label)` to the defender. The wrong predicted label is never the training target. Label inheritance assumes a label-preserving perturbation; it is not independent human annotation.
- Augment the original training pool with all accepted feedback. Replay earlier attacked images for training, but never use them as the source of a new attack. Preserve source indices, labels, budgets, norms and acceptance status.
- Do not commit rejected-session feedback to the retained pool. A retry reuses its feedback, and an accepted retry inserts it once. Keep control, validation and test images out of optimizer batches and replay.

## Reproduce the recorded controller and acceptance rules

For reproduction, use the frozen settings: `q=0.80` class-balanced attack success among the control panel's currently clean-correct examples, a coarse budget sweep and three midpoint queries. The eligible control cohort stays fixed within each session. Select the weakest evaluated passing budget; it is an observed operating point, not a certified minimum. The target is not an 80-percentage-point drop in full-cohort accuracy.

The recorded guards allow at most one percentage point of fitting clean BA loss and two points of validation clean BA loss relative to the original defender D0. Rejecting an update restores model parameters, buffers and optimizer state. One retry uses half the learning rate and half the update steps; another failure stops that trajectory. Five accepted sessions were a target, not grounds to loosen guards after observing failure.

Use fixed full-cohort robust balanced accuracy for comparisons across sessions. Conditional ASR has changing clean-correct denominators, which must remain visible. The reported robustness mean uses exactly `{0.5, 1, 2, 4}/255`; the additional `8/255` test point is excluded. Select checkpoints on validation data and freeze trajectories before test evaluation.

The recorded pilot has two accepted CNN sessions and zero accepted ResNet-18 sessions. Keep unsuccessful attempts visible. User-requested changes to targets, guards, seeds, models or budgets are separate named experiments with fresh outputs and a new protocol. Do not apply changed rules retroactively to the saved pilot.

The current runner and both full verifiers hard-code the `0.80` target; there is no target CLI option. A new target requires coordinated runner, protocol and verifier changes, with checks reading the new protocol's threshold. When using a separately modified runner, pass its path with `--gym-script` to both `code/verify_gym.py` and `code/verify_gym_outputs.py`.

## Choose the least expensive sufficient workflow

Check the committed compact evidence without training or downloading data:

```sh
python code/verify_evidence.py
```

Regenerate the current session curves and the separate historical threshold figures:

```sh
python code/plot_gym.py --study results --out .reproduction/figures
python code/plot_refinement.py --data results/refinement --coarse results/refinement/original_pareto_fronts.csv --out .reproduction/figures
```

For full runs, follow the exact download, dependency, runner and full-verifier commands in the reproducibility guide. Always pass fresh output and scratch directories. The shared model/PGD implementation is [code/run_study.py](../code/run_study.py), a byte-identical copy of the shared script from the earlier frozen-defender study; preserve cross-paper API compatibility when editing it. Full verifiers require regenerated checkpoints and raw feedback tensors absent from the compact package.

Keep [results/refinement](../results/refinement) separate: it is a retrospective test sweep against older frozen defenders trained on a different partition. Cross-round SHAP, repeated-seed method comparisons and full population co-evolution remain extensions, not measured outcomes of this pilot. The medical results do not establish clinical validity, patient independence or certified robustness.

## Finish a change

- Validate changed code and documentation. Run the evidence checks and inspect regenerated plots. Report saved-data checks separately from training or inference reruns. Never publish a manuscript in this repository.
- Keep generated plots and tables in `figures/pilot/`. Preserve the experiment directory structure. Write new runs to ignored `.reproduction/` or an external directory.
- After reviewing intentional package changes, run `python code/make_manifest.py`, then `python code/verify_evidence.py`. The manifest helper normalizes text to LF. Inspect its file list so local data cannot accidentally enter the package.
- Historical execution hashes and full-artifact audits describe the original run. If scientific code changes, revise the helper's hard-coded provenance claims that the implementation is unchanged or only newline-normalized; preserve the historical identities. Current [MANIFEST.json](../MANIFEST.json) describes the actual packaged files.
- Editing this checkout does not automatically synchronize Overleaf. Keep any requested GitHub or Overleaf update scoped to the current task.

## CSC Roihu extensions (`smart_gym/`, `experiments/`)

- `smart_gym/code/` preserves the scientific algorithms of the archived runs. Path-only export changes are listed in `docs/EXPORT_PROVENANCE.json`, with original and current hashes. Do not silently alter algorithms or rewrite original protocol hashes.
- `experiments/<run>/` contains recorded evidence, with documented path-only metadata exports (`.gitattributes` disables line-ending conversion). Never overwrite it. A new experiment gets a new folder and a new registry row in `experiments/README.md`.
- Large artifacts (checkpoints, feedback tensors) go in the GitHub Release, with SHA-256 checksums in `experiments/ARTIFACTS_SHA256.txt`.
- Keep the method labels separate: Original Gym (unchanged reference), Smart Gym, Guard-Aware Smart Gym. Validation robustness is measured with different attacks across these methods, so compare them only on a common test.
- After changes, run `python smart_gym/verify_experiments.py`, `python code/make_manifest.py` and `python code/verify_evidence.py`.

## Multi-seed runner (`runner/`)

- New experiments go through `runner/gym.py` (one run) and `runner/run_matrix.py` (the full matrix), never through edited copies of the archived scripts.
- Keep `runner/gym.py` equivalent to the archived scripts at seed 42: after any change, run `python tests/equivalence.py all ...` and keep it passing. The smoke test runs in CI.
- An experimental arm changes one factor relative to its comparison partner; add new arms to `ARMS` in `runner/run_matrix.py` with a stated role, and new planned comparisons to `COMPARISONS` in `runner/aggregate.py`.
- Each results folder is tied to one code version (`matrix_plan.json` hashes); resuming with changed code is refused. Use a new results folder for new code.
