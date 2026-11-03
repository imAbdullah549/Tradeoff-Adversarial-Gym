"""Class-aware APGD-CE budget controller for Smart Adversarial Gym.

Works on the original Gym's frozen 256-image P control panel. Only initially
correct images count in ASR denominators. No test-set access and no training.
Call select_budget(model, control_x, control_y, output_dir=...) once per
coaching session. Returns selection and detailed per-query records.

The controller is experimental: the 75%/80% targets and retry schedule are
proposals, not established optimal settings.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import csv
import json
import time
import numpy as np
import torch

from smart_attack import apgd_ce_attack


@dataclass(frozen=True)
class ControllerConfig:
    min_class_asr: float = 0.75
    target_balanced_asr: float = 0.80
    initial_steps: int = 20
    retry_steps: int = 20
    max_attempts_per_epsilon: int = 2   # initial + 1 selective fresh restart
    epsilons_255: tuple = (0.5, 1.0, 2.0, 4.0, 8.0)
    max_midpoint_queries: int = 3
    batch_size: int = 32
    seed: int = 42


class ClassAwareAPGDController:
    def __init__(self, cfg=None):
        self.cfg = cfg or ControllerConfig()
        if not (0 <= self.cfg.min_class_asr <= self.cfg.target_balanced_asr <= 1):
            raise ValueError("Invalid minimum/average targets")
        if self.cfg.max_attempts_per_epsilon < 1 or self.cfg.initial_steps < 1 or self.cfg.retry_steps < 1:
            raise ValueError("Invalid attack-work limits")
        if not self.cfg.epsilons_255 or any(e <= 0 or e > 8 for e in self.cfg.epsilons_255):
            raise ValueError("Budget grid must be within (0, 8]/255")
        self.queries = []
        self.gradient_image_evaluations = 0

    @staticmethod
    def _predict(model, x, batch_size):
        model.eval()
        dev = next(model.parameters()).device
        outputs = []
        with torch.no_grad():
            for chunk in x.split(batch_size):
                outputs.append(model(chunk.to(dev)).reshape(-1).detach().cpu())
        return torch.cat(outputs)

    def _attack_indices(self, model, x, y, indices, epsilon, steps, seed):
        """Apply APGD-CE to selected control image IDs; return adversarial logits.

        Every new APGD attack starts at the original clean image. Successful
        examples from earlier attempts remain in the overall success ledger.
        """
        device = next(model.parameters()).device
        out = []
        for offset in range(0, len(indices), self.cfg.batch_size):
            ids = indices[offset:offset + self.cfg.batch_size]
            x_orig = x[ids].to(device)
            labels = torch.from_numpy(y[ids].astype(np.int64)).to(device)
            adv = apgd_ce_attack(model, x_orig, labels, epsilon_255=float(epsilon),
                                  seed=seed + offset, n_iter=steps, n_restarts=1)
            if (adv-x_orig).abs().max().item() > float(epsilon)/255 + 1e-5:
                raise RuntimeError("APGD produced a perturbation outside epsilon")
            with torch.no_grad():
                logits = model(adv).reshape(-1).detach().cpu().numpy()
            out.append(logits)
        self.gradient_image_evaluations += len(indices)*steps
        return np.concatenate(out) if out else np.array([], dtype=np.float32)

    def _rates(self, success, eligible, y):
        return [float(success[eligible & (y == c)].mean()) for c in (0, 1)]

    def _meets(self, rates):
        return min(rates) >= self.cfg.min_class_asr and float(np.mean(rates)) >= self.cfg.target_balanced_asr

    def _query(self, model, x, y, eligible, epsilon, query_id):
        # A fresh ledger for this epsilon. Do NOT reuse attacks at a higher
        # epsilon as if they were valid for a smaller epsilon.
        success = np.zeros(len(y), dtype=bool)
        attempts = []
        for attempt in range(self.cfg.max_attempts_per_epsilon):
            rates_before = self._rates(success, eligible, y)
            if attempt == 0:
                ids = np.flatnonzero(eligible)
            else:
                if self._meets(rates_before):
                    break
                below = [c for c in (0, 1) if rates_before[c] < self.cfg.min_class_asr]
                if not below:
                    # Both class minima passed but mean is too low: focus lower-ASR class.
                    below = [int(np.argmin(rates_before))]
                ids = np.flatnonzero(eligible & ~success & np.isin(y, below))
            if not len(ids):
                break
            steps = self.cfg.initial_steps if attempt == 0 else self.cfg.retry_steps
            logits = self._attack_indices(model, x, y, ids, epsilon, steps,
                                          self.cfg.seed + query_id*100000 + attempt*10000)
            before_count = int(success.sum())
            success[ids] |= (logits >= 0) != y[ids]
            rates_after = self._rates(success, eligible, y)
            attempts.append({
                "query": query_id, "epsilon_255": float(epsilon), "attempt": attempt+1,
                "steps": steps, "attacked_images": int(len(ids)),
                "new_successes": int(success.sum())-before_count,
                "normal_asr": rates_after[0], "pneumonia_asr": rates_after[1],
                "balanced_asr": float(np.mean(rates_after)),
                "cumulative_gradient_image_evaluations": self.gradient_image_evaluations,
            })
            if self._meets(rates_after):
                break
        rates = self._rates(success, eligible, y)
        result = {"epsilon_255": float(epsilon), "normal_asr": rates[0],
                  "pneumonia_asr": rates[1], "balanced_asr": float(np.mean(rates)),
                  "passing": self._meets(rates), "attempts": attempts,
                  "eligible_normal": int((eligible & (y==0)).sum()),
                  "eligible_pneumonia": int((eligible & (y==1)).sum()),
                  "success_normal": int((success & (y==0)).sum()),
                  "success_pneumonia": int((success & (y==1)).sum())}
        self.queries.append(result)
        print(f"eps={epsilon:g}/255  normal={rates[0]:.1%} pneumonia={rates[1]:.1%} "
              f"mean={np.mean(rates):.1%}  {'PASS' if result['passing'] else 'continue'}", flush=True)
        return result

    def select_budget(self, model, control_x, control_y, output_dir=None):
        """Choose smallest evaluated budget meeting 75%-per-class and 80%-mean.

        control_x: torch.Tensor [N,1,128,128] in [0,1] (CPU is fine)
        control_y: numpy array of binary ground truth, length N.
        """
        self.queries = []
        self.gradient_image_evaluations = 0
        start = time.perf_counter()
        model.eval()
        x = control_x.detach().cpu()
        y = np.asarray(control_y).reshape(-1).astype(np.int64)
        if len(y) != len(x) or set(np.unique(y)) != {0,1}:
            raise ValueError("Expected paired images and binary labels")
        if float(x.min()) < 0 or float(x.max()) > 1:
            raise ValueError("Expected raw [0,1] image tensor")
        clean = self._predict(model, x, self.cfg.batch_size).numpy()
        eligible = ((clean >= 0).astype(np.int64) == y)
        if any(int(np.sum(eligible & (y==c))) < 16 for c in (0,1)):
            raise ValueError("Insufficient initially correct control images per class")

        for i, eps in enumerate(sorted(set(self.cfg.epsilons_255))):
            self._query(model,x,y,eligible,eps,i)
        passed = [r for r in self.queries if r['passing']]
        if passed:
            for _ in range(self.cfg.max_midpoint_queries):
                passing_eps = min(r['epsilon_255'] for r in self.queries if r['passing'])
                failed_lower = [r['epsilon_255'] for r in self.queries if not r['passing'] and r['epsilon_255'] < passing_eps]
                if not failed_lower:
                    break
                lo = max(failed_lower)
                middle = (lo+passing_eps)/2
                self._query(model,x,y,eligible,middle,len(self.queries))
        passed = [r for r in self.queries if r['passing']]
        selected = min(passed, key=lambda r:r['epsilon_255']) if passed else None
        summary = {"selected_epsilon_255": selected['epsilon_255'] if selected else None,
                   "selected_balanced_asr": selected['balanced_asr'] if selected else None,
                   "selected_normal_asr": selected['normal_asr'] if selected else None,
                   "selected_pneumonia_asr": selected['pneumonia_asr'] if selected else None,
                   "eligible_normal": int((eligible&(y==0)).sum()),
                   "eligible_pneumonia": int((eligible&(y==1)).sum()),
                   "gradient_image_evaluations": int(self.gradient_image_evaluations),
                   "elapsed_seconds": time.perf_counter()-start,
                   "config": asdict(self.cfg), "queries": self.queries}
        if output_dir is not None:
            path = Path(output_dir)
            path.mkdir(parents=True,exist_ok=True)
            (path/'controller_summary.json').write_text(json.dumps(summary,indent=2))
            rows = [a for q in self.queries for a in q['attempts']]
            if rows:
                with (path/'controller_attempts.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        return summary
