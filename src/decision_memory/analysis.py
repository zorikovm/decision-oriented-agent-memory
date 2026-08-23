from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHOD_LABELS = {
    "no_memory": "No memory",
    "random": "Random",
    "recency": "Recency",
    "semantic": "Semantic",
    "decision": "Decision",
    "robust_decision": "Robust decision",
    "oracle": "Oracle",
    "tfidf": "TF-IDF",
}


def bootstrap_ci(values: np.ndarray, seed: int = 2026, n_resamples: int = 5000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(n_resamples, len(values)), replace=True).mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(low), float(high)


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["alignment", "feedback_noise", "memory_budget", "method"]
    records: list[dict[str, float | int | str]] = []
    for group, values in frame.groupby(keys, sort=True):
        accuracy = values["accuracy"].to_numpy()
        low, high = bootstrap_ci(accuracy)
        records.append(
            {
                **dict(zip(keys, group, strict=True)),
                "accuracy_mean": float(accuracy.mean()),
                "accuracy_std": float(accuracy.std(ddof=1)),
                "ci95_low": low,
                "ci95_high": high,
                "coverage_mean": float(values["evidence_coverage"].mean()),
                "retrieval_latency_ms": float(values["retrieval_latency_ms"].mean()),
                "n_episodes": len(values),
            }
        )
    return pd.DataFrame(records)


def paired_method_difference(
    frame: pd.DataFrame,
    *,
    left: str,
    right: str,
    alignment: float,
    feedback_noise: float,
    memory_budget: int,
) -> dict[str, float]:
    subset = frame[
        (frame.alignment == alignment)
        & (frame.feedback_noise == feedback_noise)
        & (frame.memory_budget == memory_budget)
        & (frame.method.isin([left, right]))
    ]
    pivot = subset.pivot(index="episode_seed", columns="method", values="accuracy").dropna()
    differences = (pivot[left] - pivot[right]).to_numpy()
    low, high = bootstrap_ci(differences)
    return {"mean": float(differences.mean()), "ci95_low": low, "ci95_high": high, "n": int(len(differences))}


def _plot_lines(data: pd.DataFrame, x: str, path: Path, title: str, xlabel: str) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for method in ("recency", "tfidf", "semantic", "decision", "robust_decision", "oracle"):
        part = data[data.method == method].sort_values(x)
        if part.empty:
            continue
        ax.plot(part[x], part.accuracy_mean, marker="o", linewidth=2, label=METHOD_LABELS[method])
        ax.fill_between(part[x], part.ci95_low, part.ci95_high, alpha=0.12)
    ax.set(title=title, xlabel=xlabel, ylabel="Online accuracy", ylim=(0.15, 1.02))
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def analyze_results(results_path: Path, output_dir: Path) -> dict[str, object]:
    frame = pd.read_csv(results_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(frame)
    summary.to_csv(output_dir / "summary.csv", index=False)

    budgets = sorted(frame.memory_budget.unique())
    reference_k = 4 if 4 in budgets else budgets[len(budgets) // 2]
    align_plot = summary[
        (summary.feedback_noise == 0.0) & (summary.memory_budget == reference_k)
    ]
    _plot_lines(
        align_plot,
        "alignment",
        output_dir / "accuracy_vs_alignment.png",
        f"Description–decision alignment (K={reference_k})",
        "Alignment probability",
    )

    noise_plot = summary[(summary.alignment == 0.0) & (summary.memory_budget == reference_k)]
    _plot_lines(
        noise_plot,
        "feedback_noise",
        output_dir / "accuracy_vs_noise.png",
        f"Feedback corruption (alignment=0, K={reference_k})",
        "Feedback noise",
    )

    budget_plot = summary[(summary.alignment == 0.0) & (summary.feedback_noise == 0.0)]
    _plot_lines(
        budget_plot,
        "memory_budget",
        output_dir / "accuracy_vs_budget.png",
        "Runtime memory budget (alignment=0)",
        "Retrieved memories K",
    )

    h1: dict[str, dict[str, float]] = {}
    for alignment in sorted(frame.alignment.unique()):
        h1[str(alignment)] = paired_method_difference(
            frame,
            left="decision",
            right="semantic",
            alignment=float(alignment),
            feedback_noise=0.0,
            memory_budget=reference_k,
        )
    h2: dict[str, dict[str, float]] = {}
    for noise in sorted(frame.feedback_noise.unique()):
        h2[str(noise)] = paired_method_difference(
            frame,
            left="robust_decision",
            right="decision",
            alignment=0.0,
            feedback_noise=float(noise),
            memory_budget=reference_k,
        )
    tests: dict[str, object] = {"reference_memory_budget": reference_k, "H1_decision_minus_semantic": h1, "H2_robust_minus_decision": h2}
    with (output_dir / "hypothesis_tests.json").open("w", encoding="utf-8") as handle:
        json.dump(tests, handle, indent=2)

    clean = summary[summary.feedback_noise == 0.0]
    accuracy = clean[clean.method.isin(["semantic", "decision"])].pivot(
        index=["alignment", "memory_budget"], columns="method", values="accuracy_mean"
    )
    coverage = clean[clean.method.isin(["semantic", "decision"])].pivot(
        index=["alignment", "memory_budget"], columns="method", values="coverage_mean"
    )
    gap_frame = pd.DataFrame(
        {
            "accuracy_gap": accuracy["decision"] - accuracy["semantic"],
            "coverage_gap": coverage["decision"] - coverage["semantic"],
        }
    )
    posthoc: dict[str, object] = {
        "coverage_accuracy_gap_spearman": float(gap_frame.corr(method="spearman").iloc[0, 1]),
    }
    if "tfidf" in set(frame.method):
        posthoc["decision_minus_tfidf_alignment_0_k4"] = paired_method_difference(
            frame,
            left="decision",
            right="tfidf",
            alignment=0.0,
            feedback_noise=0.0,
            memory_budget=reference_k,
        )
    with (output_dir / "posthoc_checks.json").open("w", encoding="utf-8") as handle:
        json.dump(posthoc, handle, indent=2)
    return tests
