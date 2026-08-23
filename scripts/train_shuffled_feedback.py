from __future__ import annotations

import shutil
from pathlib import Path

from decision_memory.training import TrainingConfig, train_one_encoder


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    source = ROOT / "artifacts/main/semantic_encoder.pt"
    output_dir = ROOT / "artifacts/shuffled_feedback"
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, output_dir / "semantic_encoder.pt")
    config = TrainingConfig(
        n_train_pairs=8000,
        n_validation_pairs=2000,
        epochs=8,
        batch_size=256,
        learning_rate=2e-3,
        weight_decay=1e-4,
        seed=17,
        threads=8,
        train_feedback_noise=0.75,
    )
    history = train_one_encoder(
        objective="decision",
        config=config,
        output_path=output_dir / "decision_encoder.pt",
    )
    print(history[-1])


if __name__ == "__main__":
    main()
