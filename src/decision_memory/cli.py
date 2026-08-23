from __future__ import annotations

import argparse
from dataclasses import fields
from pathlib import Path

import yaml

from .analysis import analyze_results
from .audit import representation_audit
from .evaluation import EvaluationConfig, evaluate_grid
from .training import TrainingConfig, train_encoders
from .tuning import TuningConfig, tune_hyperparameters


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_yaml(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _make_dataclass(cls, values: dict[str, object]):
    allowed = {item.name for item in fields(cls)}
    kwargs = {key: value for key, value in values.items() if key in allowed}
    for key in ("alignments", "memory_budgets", "feedback_noise", "seeds"):
        if key in kwargs:
            kwargs[key] = tuple(kwargs[key])
    return cls(**kwargs)


def run(config_path: Path, stages: tuple[str, ...]) -> None:
    config = _load_yaml(config_path)
    artifact_dir = PROJECT_ROOT / str(config.get("artifact_dir", "artifacts/main"))
    results_path = PROJECT_ROOT / str(config.get("results_path", "results/main/raw_results.csv"))
    analysis_dir = PROJECT_ROOT / str(config.get("analysis_dir", "results/main"))
    if "train" in stages:
        history = train_encoders(_make_dataclass(TrainingConfig, config["training"]), artifact_dir)
        print(f"trained encoders; final rows: {history[-2:]}")
    if "tune" in stages:
        selected = tune_hyperparameters(_make_dataclass(TuningConfig, config["tuning"]), artifact_dir)
        print(f"selected validation hyperparameters: {selected}")
    if "evaluate" in stages:
        evaluation_values = dict(config["evaluation"])
        selected_path = artifact_dir / "selected_hyperparameters.json"
        if selected_path.exists():
            import json

            with selected_path.open(encoding="utf-8") as handle:
                evaluation_values.update(json.load(handle)["selected"])
        frame = evaluate_grid(_make_dataclass(EvaluationConfig, evaluation_values), artifact_dir, results_path)
        print(f"wrote {len(frame)} episode-method rows to {results_path}")
    if "analyze" in stages:
        tests = analyze_results(results_path, analysis_dir)
        print(tests)
    if "audit" in stages:
        frame = representation_audit(artifact_dir, analysis_dir / "representation_audit.csv")
        print(frame.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Decision-oriented memory experiment")
    parser.add_argument("command", choices=("train", "tune", "evaluate", "analyze", "audit", "run-all"))
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/full.yaml")
    args = parser.parse_args()
    stages = ("train", "tune", "evaluate", "analyze", "audit") if args.command == "run-all" else (args.command,)
    run(args.config, stages)


if __name__ == "__main__":
    main()
