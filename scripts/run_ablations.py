from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def run(*args: str) -> None:
    env = dict(os.environ)
    env.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
    subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=True)


def make_summary() -> None:
    sources = {
        "original": ROOT / "results/main/raw_results.csv",
        "mask_topic": ROOT / "results/ablations/mask_topic.csv",
        "mask_cue": ROOT / "results/ablations/mask_cue.csv",
        "shuffled_feedback": ROOT / "results/ablations/shuffled_feedback.csv",
    }
    rows: list[dict[str, float | str]] = []
    for ablation, path in sources.items():
        frame = pd.read_csv(path)
        frame = frame[
            (frame.feedback_noise == 0.0)
            & (frame.memory_budget == 4)
            & frame.method.isin(["semantic", "tfidf", "decision", "robust_decision"])
        ]
        for (alignment, method), values in frame.groupby(["alignment", "method"]):
            rows.append(
                {
                    "ablation": ablation,
                    "alignment": alignment,
                    "method": method,
                    "accuracy": float(values.accuracy.mean()),
                    "evidence_coverage": float(values.evidence_coverage.mean()),
                }
            )
    pd.DataFrame(rows).to_csv(ROOT / "results/ablations/summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-shuffled-train", action="store_true")
    args = parser.parse_args()
    run("-m", "decision_memory.cli", "evaluate", "--config", "configs/ablation_mask_topic.yaml")
    run("-m", "decision_memory.cli", "evaluate", "--config", "configs/ablation_mask_cue.yaml")
    if not args.skip_shuffled_train:
        run("scripts/train_shuffled_feedback.py")
    run("-m", "decision_memory.cli", "evaluate", "--config", "configs/ablation_shuffled_feedback.yaml")
    make_summary()
    print("wrote results/ablations/summary.csv")


if __name__ == "__main__":
    main()
