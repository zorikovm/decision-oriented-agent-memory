from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np


METHODS = ("no_memory", "random", "recency", "semantic", "decision", "robust_decision", "oracle", "tfidf")


@dataclass(frozen=True)
class RetrievalResult:
    indices: np.ndarray
    latency_ms: float


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    if len(scores) <= k:
        return np.argsort(scores)[::-1].astype(np.int64)
    candidates = np.argpartition(scores, -k)[-k:]
    return candidates[np.argsort(scores[candidates])[::-1]].astype(np.int64)


def causal_reliability(
    past_similarity: np.ndarray,
    feedback: np.ndarray,
    *,
    temperature: float = 0.15,
) -> np.ndarray:
    """Estimate whether each memory agrees with decision-near past memories."""
    n = len(feedback)
    if n <= 1:
        return np.full(n, 0.5, dtype=np.float64)
    scaled = np.clip(past_similarity / temperature, -30.0, 30.0)
    weights = np.exp(scaled)
    np.fill_diagonal(weights, 0.0)
    agreement = feedback[:, None] == feedback[None, :]
    numerator = (weights * agreement).sum(axis=1) + 1.0
    denominator = weights.sum(axis=1) + 2.0
    return numerator / denominator


def retrieve(
    *,
    method: str,
    k: int,
    step: int,
    semantic_similarity: np.ndarray,
    tfidf_similarity: np.ndarray,
    decision_similarity: np.ndarray,
    feedback: np.ndarray,
    rules: np.ndarray,
    query_rule: int,
    rng: np.random.Generator,
    reliability_alpha: float,
    reliability_temperature: float,
    reliability_candidate_multiplier: int,
) -> RetrievalResult:
    start = perf_counter()
    if step == 0 or method == "no_memory":
        indices = np.empty(0, dtype=np.int64)
    elif method == "random":
        indices = np.sort(rng.choice(step, size=min(k, step), replace=False)).astype(np.int64)
    elif method == "recency":
        indices = np.arange(max(0, step - k), step, dtype=np.int64)
    elif method == "semantic":
        indices = top_k(semantic_similarity[step, :step], k)
    elif method == "tfidf":
        indices = top_k(tfidf_similarity[step, :step], k)
    elif method == "decision":
        indices = top_k(decision_similarity[step, :step], k)
    elif method == "robust_decision":
        reliability = causal_reliability(
            decision_similarity[:step, :step],
            feedback[:step],
            temperature=reliability_temperature,
        )
        base_score = decision_similarity[step, :step]
        candidate_count = min(step, max(k, reliability_candidate_multiplier * k))
        candidates = top_k(base_score, candidate_count)
        # Reliability may remove a suspicious item, but cannot rescue a remote,
        # irrelevant item from outside the decision-aware shortlist.
        rerank_score = base_score[candidates] - reliability_alpha * (1.0 - reliability[candidates])
        indices = candidates[top_k(rerank_score, k)]
    elif method == "oracle":
        matching = np.flatnonzero(rules[:step] == query_rule)
        indices = matching[-k:].astype(np.int64)
    else:
        raise ValueError(method)
    return RetrievalResult(indices=indices, latency_ms=(perf_counter() - start) * 1000.0)


def predict_action(
    *,
    indices: np.ndarray,
    query_decision_similarity: np.ndarray,
    feedback: np.ndarray,
    n_actions: int,
    temperature: float,
    rng: np.random.Generator,
) -> int:
    if len(indices) == 0:
        return int(rng.integers(n_actions))
    scores = query_decision_similarity[indices]
    weights = np.exp((scores - scores.max()) / temperature)
    votes = np.bincount(feedback[indices], weights=weights, minlength=n_actions)
    winners = np.flatnonzero(np.isclose(votes, votes.max()))
    return int(rng.choice(winners))
