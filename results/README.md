# Original pilot evidence (`results/`)

Recorded evidence of the single-seed (seed 42) PGD pilot on PneumoniaMNIST+, run on an RTX 3060 laptop GPU (CUDA 12.1, PyTorch 2.5.1; see [`../requirements-gpu.txt`](../requirements-gpu.txt)). It covers the compact CNN and ResNet-18 pilot runs reported in the paper.

| File or folder | Contents |
|---|---|
| `protocol.json`, `split.json`, `dataset_provenance.json`, `environment_versions.json` | Settings, data split, dataset source and software versions |
| `sessions.csv`, `attempts.csv`, `feedback_sessions.csv`, `feedback_provenance.csv` | Accepted iterations, every update attempt with its guard decision, and feedback provenance |
| `validation_curves.csv`, `test_curves.csv`, `clean_class_recalls.csv` | Validation and frozen test results per budget, and clean class recalls |
| `*_logits/` | Compact clean, control, validation and test logits used by the verifiers |
| `final_results_summary.*`, `analysis_summary.csv`, `costs.json` | Summary tables and runtime |
| `refinement/` | An earlier retrospective test sweep on different frozen checkpoints (not a Gym training run) |
| `verification.json`, `implementation_verification.json` | Records of earlier checks of the full local artifacts |

These files are recorded evidence and are not edited. Recompute and check them on a CPU with `python code/verify_evidence.py`; regenerate the pilot plots in [`../figures/pilot/`](../figures/pilot/) with `make figures`. See [`../docs/REPRODUCIBILITY.md`](../docs/REPRODUCIBILITY.md).
