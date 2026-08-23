from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .domain import ACTIONS, generate_episode, iter_texts
from .evaluation import _stable_seed
from .model import embed_texts, load_encoder
from .retrieval import predict_action, retrieve


@dataclass(frozen=True)
class TuningConfig:
    action_temperatures: tuple[float, ...] = (0.05, 0.1, 0.2, 0.4)
    reliability_alphas: tuple[float, ...] = (0.0, 0.02, 0.05, 0.1, 0.2)
    reliability_temperatures: tuple[float, ...] = (0.05, 0.15, 0.3)
    candidate_multipliers: tuple[int, ...] = (2, 4)
    seeds: tuple[int, ...] = tuple(range(6))
    n_steps: int = 100
    warmup_steps: int = 20
    memory_budget: int = 4


@dataclass(frozen=True)
class CachedEpisode:
    episode_seed: int
    alignment: float
    noise: float
    semantic_similarity: np.ndarray
    decision_similarity: np.ndarray
    feedback: np.ndarray
    rules: np.ndarray
    true_actions: np.ndarray


def _make_cache(config: TuningConfig, artifact_dir: Path) -> list[CachedEpisode]:
    semantic_model, semantic_tokenizer, _ = load_encoder(artifact_dir / "semantic_encoder.pt")
    decision_model, decision_tokenizer, _ = load_encoder(artifact_dir / "decision_encoder.pt")
    cache: list[CachedEpisode] = []
    for alignment in (0.0, 1.0):
        for noise in (0.0, 0.2, 0.4):
            for seed in config.seeds:
                episode_seed = _stable_seed(seed + 1000, alignment, noise)
                situations = generate_episode(
                    episode=seed,
                    n_steps=config.n_steps,
                    alignment=alignment,
                    feedback_noise=noise,
                    split="validation",
                    seed=episode_seed,
                )
                texts = iter_texts(situations)
                semantic = embed_texts(semantic_model, semantic_tokenizer, texts).numpy()
                decision = embed_texts(decision_model, decision_tokenizer, texts).numpy()
                cache.append(
                    CachedEpisode(
                        episode_seed=episode_seed,
                        alignment=alignment,
                        noise=noise,
                        semantic_similarity=semantic @ semantic.T,
                        decision_similarity=decision @ decision.T,
                        feedback=np.asarray([item.feedback_action for item in situations]),
                        rules=np.asarray([item.rule for item in situations]),
                        true_actions=np.asarray([item.true_action for item in situations]),
                    )
                )
    return cache


def _accuracy(
    episode: CachedEpisode,
    *,
    method: str,
    config: TuningConfig,
    action_temperature: float,
    reliability_alpha: float,
    reliability_temperature: float,
    candidate_multiplier: int,
) -> float:
    rng = np.random.default_rng(episode.episode_seed + (13 if method == "decision" else 37))
    correct: list[int] = []
    for step in range(config.n_steps):
        result = retrieve(
            method=method,
            k=config.memory_budget,
            step=step,
            semantic_similarity=episode.semantic_similarity,
            tfidf_similarity=episode.semantic_similarity,
            decision_similarity=episode.decision_similarity,
            feedback=episode.feedback,
            rules=episode.rules,
            query_rule=int(episode.rules[step]),
            rng=rng,
            reliability_alpha=reliability_alpha,
            reliability_temperature=reliability_temperature,
            reliability_candidate_multiplier=candidate_multiplier,
        )
        action = predict_action(
            indices=result.indices,
            query_decision_similarity=episode.decision_similarity[step],
            feedback=episode.feedback,
            n_actions=len(ACTIONS),
            temperature=action_temperature,
            rng=rng,
        )
        if step >= config.warmup_steps:
            correct.append(int(action == episode.true_actions[step]))
    return float(np.mean(correct))


def tune_hyperparameters(config: TuningConfig, artifact_dir: Path) -> dict[str, float | int]:
    cache = _make_cache(config, artifact_dir)
    action_rows: list[dict[str, float]] = []
    clean = [episode for episode in cache if episode.noise == 0.0]
    for temperature in config.action_temperatures:
        values = [
            _accuracy(
                episode,
                method="decision",
                config=config,
                action_temperature=temperature,
                reliability_alpha=0.0,
                reliability_temperature=0.15,
                candidate_multiplier=4,
            )
            for episode in clean
        ]
        action_rows.append({"action_temperature": temperature, "validation_accuracy": float(np.mean(values))})
    action_frame = pd.DataFrame(action_rows).sort_values(
        ["validation_accuracy", "action_temperature"], ascending=[False, True]
    )
    action_temperature = float(action_frame.iloc[0].action_temperature)

    baseline_by_noise = {
        noise: float(
            np.mean(
                [
                    _accuracy(
                        episode,
                        method="decision",
                        config=config,
                        action_temperature=action_temperature,
                        reliability_alpha=0.0,
                        reliability_temperature=0.15,
                        candidate_multiplier=4,
                    )
                    for episode in cache
                    if episode.alignment == 0.0 and episode.noise == noise
                ]
            )
        )
        for noise in (0.0, 0.2, 0.4)
    }

    robust_rows: list[dict[str, float | int]] = []
    for alpha in config.reliability_alphas:
        for reliability_temperature in config.reliability_temperatures:
            for multiplier in config.candidate_multipliers:
                accuracy_by_noise: dict[float, float] = {}
                for noise in (0.0, 0.2, 0.4):
                    values = [
                        _accuracy(
                            episode,
                            method="robust_decision",
                            config=config,
                            action_temperature=action_temperature,
                            reliability_alpha=alpha,
                            reliability_temperature=reliability_temperature,
                            candidate_multiplier=multiplier,
                        )
                        for episode in cache
                        if episode.alignment == 0.0 and episode.noise == noise
                    ]
                    accuracy_by_noise[noise] = float(np.mean(values))
                clean_loss = max(0.0, baseline_by_noise[0.0] - accuracy_by_noise[0.0] - 0.01)
                noisy_gain = np.mean(
                    [accuracy_by_noise[0.2] - baseline_by_noise[0.2], accuracy_by_noise[0.4] - baseline_by_noise[0.4]]
                )
                robust_rows.append(
                    {
                        "reliability_alpha": alpha,
                        "reliability_temperature": reliability_temperature,
                        "candidate_multiplier": multiplier,
                        "accuracy_noise_0": accuracy_by_noise[0.0],
                        "accuracy_noise_02": accuracy_by_noise[0.2],
                        "accuracy_noise_04": accuracy_by_noise[0.4],
                        "noisy_gain": float(noisy_gain),
                        "clean_loss_beyond_1pp": float(clean_loss),
                        "selection_score": float(noisy_gain - 2.0 * clean_loss),
                    }
                )
    robust_frame = pd.DataFrame(robust_rows).sort_values(
        ["selection_score", "reliability_alpha"], ascending=[False, True]
    )
    best = robust_frame.iloc[0]
    selected: dict[str, float | int] = {
        "action_temperature": action_temperature,
        "reliability_alpha": float(best.reliability_alpha),
        "reliability_temperature": float(best.reliability_temperature),
        "reliability_candidate_multiplier": int(best.candidate_multiplier),
    }
    artifact_dir.mkdir(parents=True, exist_ok=True)
    action_frame.to_csv(artifact_dir / "action_temperature_tuning.csv", index=False)
    robust_frame.to_csv(artifact_dir / "robust_tuning.csv", index=False)
    with (artifact_dir / "selected_hyperparameters.json").open("w", encoding="utf-8") as handle:
        json.dump({"selected": selected, "decision_baseline_by_noise": baseline_by_noise}, handle, indent=2)
    return selected
