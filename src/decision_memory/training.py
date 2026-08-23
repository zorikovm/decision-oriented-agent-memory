from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .domain import all_training_texts, generate_episode
from .model import EncoderConfig, TinyTextTransformer, save_encoder
from .tokenizer import WordTokenizer


@dataclass(frozen=True)
class TrainingConfig:
    n_train_pairs: int = 8000
    n_validation_pairs: int = 2000
    epochs: int = 8
    batch_size: int = 256
    learning_rate: float = 2e-3
    weight_decay: float = 1e-4
    seed: int = 17
    threads: int = 8
    train_feedback_noise: float = 0.0


def set_determinism(seed: int, threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def make_pairs(
    *,
    objective: str,
    split: str,
    n_pairs: int,
    seed: int,
    feedback_noise: float,
) -> tuple[list[str], list[str], np.ndarray]:
    """Balanced pairs; decision labels use feedback equality, never latent rules."""
    if objective not in {"semantic", "decision"}:
        raise ValueError(objective)
    rng = np.random.default_rng(seed)
    left: list[str] = []
    right: list[str] = []
    labels: list[float] = []
    episode = 0
    while len(labels) < n_pairs:
        items = generate_episode(
            episode=episode,
            n_steps=96,
            alignment=float(rng.uniform(0.0, 1.0)),
            feedback_noise=feedback_noise if objective == "decision" else 0.0,
            split=split,
            seed=int(rng.integers(2**31 - 1)),
        )
        for target in (0, 1):
            if len(labels) >= n_pairs:
                break
            anchor_id = int(rng.integers(len(items)))
            anchor = items[anchor_id]
            if objective == "decision":
                candidates = [
                    i
                    for i, item in enumerate(items)
                    if i != anchor_id and int(item.feedback_action == anchor.feedback_action) == target
                ]
            else:
                candidates = [
                    i for i, item in enumerate(items) if i != anchor_id and int(item.topic == anchor.topic) == target
                ]
            if not candidates:
                continue
            other = items[int(rng.choice(candidates))]
            left.append(anchor.text)
            right.append(other.text)
            labels.append(float(target))
        episode += 1
    return left, right, np.asarray(labels, dtype=np.float32)


@torch.inference_mode()
def pair_metrics(model: TinyTextTransformer, loader: DataLoader) -> dict[str, float]:
    model.eval()
    logits: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for left, right, target in loader:
        logits.append(model.pair_logits(left, right).cpu().numpy())
        labels.append(target.cpu().numpy())
    y_score = np.concatenate(logits)
    y_true = np.concatenate(labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_score >= 0.0)),
        "auc": float(roc_auc_score(y_true, y_score)),
    }


def train_one_encoder(
    *,
    objective: str,
    config: TrainingConfig,
    output_path: Path,
) -> list[dict[str, float | int | str]]:
    set_determinism(config.seed + (0 if objective == "semantic" else 1000), config.threads)
    tokenizer = WordTokenizer.build(all_training_texts())
    train = make_pairs(
        objective=objective,
        split="train",
        n_pairs=config.n_train_pairs,
        seed=config.seed + 11,
        feedback_noise=config.train_feedback_noise,
    )
    validation = make_pairs(
        objective=objective,
        split="validation",
        n_pairs=config.n_validation_pairs,
        seed=config.seed + 29,
        feedback_noise=config.train_feedback_noise,
    )

    def dataset(data: tuple[list[str], list[str], np.ndarray]) -> TensorDataset:
        return TensorDataset(
            tokenizer.batch_encode(data[0]),
            tokenizer.batch_encode(data[1]),
            torch.tensor(data[2], dtype=torch.float32),
        )

    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(dataset(train), batch_size=config.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(dataset(validation), batch_size=config.batch_size, shuffle=False)
    model_config = EncoderConfig(vocab_size=len(tokenizer.token_to_id), max_length=tokenizer.max_length)
    model = TinyTextTransformer(model_config, pad_id=tokenizer.pad_id)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    criterion = nn.BCEWithLogitsLoss()
    history: list[dict[str, float | int | str]] = []
    best_auc = -np.inf
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, config.epochs + 1):
        model.train()
        losses: list[float] = []
        for left, right, target in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model.pair_logits(left, right), target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        metrics = pair_metrics(model, val_loader)
        row: dict[str, float | int | str] = {
            "objective": objective,
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "validation_accuracy": metrics["accuracy"],
            "validation_auc": metrics["auc"],
        }
        history.append(row)
        if metrics["auc"] > best_auc:
            best_auc = metrics["auc"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    save_encoder(output_path, model, tokenizer, {"objective": objective, "training": asdict(config), "best_auc": best_auc})
    return history


def train_encoders(config: TrainingConfig, artifact_dir: Path) -> list[dict[str, float | int | str]]:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float | int | str]] = []
    for objective in ("semantic", "decision"):
        history.extend(
            train_one_encoder(
                objective=objective,
                config=config,
                output_path=artifact_dir / f"{objective}_encoder.pt",
            )
        )
    with (artifact_dir / "training_history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    return history
