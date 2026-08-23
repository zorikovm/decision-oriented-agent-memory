from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .domain import ACTIONS, ablate_text, all_training_texts, generate_episode
from .model import embed_texts, load_encoder
from .retrieval import METHODS, predict_action, retrieve


@dataclass(frozen=True)
class EvaluationConfig:
    alignments: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    memory_budgets: tuple[int, ...] = (1, 2, 4, 8)
    feedback_noise: tuple[float, ...] = (0.0, 0.1, 0.2, 0.4)
    seeds: tuple[int, ...] = tuple(range(10))
    n_steps: int = 120
    warmup_steps: int = 20
    action_temperature: float = 0.12
    reliability_alpha: float = 0.5
    reliability_temperature: float = 0.15
    reliability_candidate_multiplier: int = 4
    split: str = "test"
    text_ablation: str = "none"


def _stable_seed(seed: int, alignment: float, noise: float) -> int:
    return int(seed * 1_000_003 + round(alignment * 10_000) * 101 + round(noise * 10_000) * 17 + 91)


def evaluate_grid(config: EvaluationConfig, artifact_dir: Path, output_path: Path) -> pd.DataFrame:
    semantic_model, semantic_tokenizer, _ = load_encoder(artifact_dir / "semantic_encoder.pt")
    decision_model, decision_tokenizer, _ = load_encoder(artifact_dir / "decision_encoder.pt")
    rows: list[dict[str, float | int | str]] = []
    tfidf_vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(all_training_texts())

    for alignment in config.alignments:
        for noise in config.feedback_noise:
            for seed in config.seeds:
                episode_seed = _stable_seed(seed, alignment, noise)
                situations = generate_episode(
                    episode=seed,
                    n_steps=config.n_steps,
                    alignment=alignment,
                    feedback_noise=noise,
                    split=config.split,
                    seed=episode_seed,
                )
                texts = [ablate_text(item.text, item.topic, item.rule, config.text_ablation) for item in situations]
                encode_start = perf_counter()
                semantic_embeddings = embed_texts(semantic_model, semantic_tokenizer, texts).numpy()
                decision_embeddings = embed_texts(decision_model, decision_tokenizer, texts).numpy()
                encoding_ms = (perf_counter() - encode_start) * 1000.0
                semantic_similarity = semantic_embeddings @ semantic_embeddings.T
                decision_similarity = decision_embeddings @ decision_embeddings.T
                tfidf_embeddings = tfidf_vectorizer.transform(texts)
                tfidf_similarity = (tfidf_embeddings @ tfidf_embeddings.T).toarray()
                feedback = np.asarray([item.feedback_action for item in situations], dtype=np.int64)
                rules = np.asarray([item.rule for item in situations], dtype=np.int64)
                true_actions = np.asarray([item.true_action for item in situations], dtype=np.int64)

                for k in config.memory_budgets:
                    for method_id, method in enumerate(METHODS):
                        rng = np.random.default_rng(episode_seed + 100_003 * (method_id + 1) + 997 * k)
                        correct: list[int] = []
                        covered: list[int] = []
                        latencies: list[float] = []
                        for step in range(config.n_steps):
                            result = retrieve(
                                method=method,
                                k=k,
                                step=step,
                                semantic_similarity=semantic_similarity,
                                tfidf_similarity=tfidf_similarity,
                                decision_similarity=decision_similarity,
                                feedback=feedback,
                                rules=rules,
                                query_rule=int(rules[step]),
                                rng=rng,
                                reliability_alpha=config.reliability_alpha,
                                reliability_temperature=config.reliability_temperature,
                                reliability_candidate_multiplier=config.reliability_candidate_multiplier,
                            )
                            action = predict_action(
                                indices=result.indices,
                                query_decision_similarity=decision_similarity[step],
                                feedback=feedback,
                                n_actions=len(ACTIONS),
                                temperature=config.action_temperature,
                                rng=rng,
                            )
                            if step >= config.warmup_steps:
                                correct.append(int(action == true_actions[step]))
                                covered.append(int(np.any(rules[result.indices] == rules[step])))
                                latencies.append(result.latency_ms)
                        accuracy = float(np.mean(correct))
                        rows.append(
                            {
                                "seed": seed,
                                "episode_seed": episode_seed,
                                "alignment": alignment,
                                "feedback_noise": noise,
                                "memory_budget": k,
                                "method": method,
                                "accuracy": accuracy,
                                "cumulative_regret": float(len(correct) - sum(correct)),
                                "evidence_coverage": float(np.mean(covered)),
                                "retrieval_latency_ms": float(np.mean(latencies)),
                                "encoding_latency_ms_per_step": encoding_ms / config.n_steps,
                                "n_evaluated_steps": len(correct),
                            }
                        )
    frame = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    return frame
