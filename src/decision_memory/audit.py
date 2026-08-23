from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, roc_auc_score

from .model import load_encoder
from .training import make_pairs


@torch.inference_mode()
def _score_pairs(model, tokenizer, left: list[str], right: list[str], batch_size: int = 256) -> np.ndarray:
    scores: list[np.ndarray] = []
    for start in range(0, len(left), batch_size):
        left_ids = tokenizer.batch_encode(left[start : start + batch_size])
        right_ids = tokenizer.batch_encode(right[start : start + batch_size])
        scores.append(model.pair_logits(left_ids, right_ids).cpu().numpy())
    return np.concatenate(scores)


def representation_audit(artifact_dir: Path, output_path: Path, n_pairs: int = 4000) -> pd.DataFrame:
    datasets = {
        objective: make_pairs(
            objective=objective,
            split="test",
            n_pairs=n_pairs,
            seed=700 + i,
            feedback_noise=0.0,
        )
        for i, objective in enumerate(("semantic", "decision"))
    }
    rows: list[dict[str, float | str]] = []
    for encoder_name in ("semantic", "decision"):
        model, tokenizer, _ = load_encoder(artifact_dir / f"{encoder_name}_encoder.pt")
        for target_name, (left, right, labels) in datasets.items():
            scores = _score_pairs(model, tokenizer, left, right)
            rows.append(
                {
                    "encoder": encoder_name,
                    "pair_target": target_name,
                    "auc": float(roc_auc_score(labels, scores)),
                    "accuracy_at_zero": float(accuracy_score(labels, scores >= 0.0)),
                }
            )
    frame = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    return frame
