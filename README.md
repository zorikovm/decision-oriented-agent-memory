# Decision-Oriented Memory for Lifelong Agents

Controlled experiments on whether agent memory should preserve experiences that change future decisions rather than experiences that are merely recent or semantically similar.

## Research question

Can decision-oriented memory outperform recency- and similarity-based memory under the same memory and retrieval budgets?

The project studies two controlled regimes:

1. **Aligned:** semantic similarity is predictive of decision utility.
2. **Misaligned:** surface similarity and decision utility are deliberately decoupled.

## Hypotheses

- **H1 — central:** decision-oriented memory should help most in the misaligned regime.
- **H2 — boundary condition:** its advantage should shrink or disappear in the aligned regime, where semantic retrieval is already a good proxy for utility.
- **H3 — own hypothesis (placeholder):** define the final additional hypothesis in [`docs/hypotheses.md`](docs/hypotheses.md) before running confirmatory experiments.

## Repository layout

```text
configs/              experiment configurations
docs/                 hypotheses, protocol, and chronological research log
reports/              final report and generated figures
results/              metrics and aggregated tables (not large raw artifacts)
scripts/              reproducible entry points
src/lifelong_memory/  environment, agent, memory methods, evaluation
tests/                 unit and invariant tests
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
python -m lifelong_memory.run --config configs/smoke.yaml
```

The final reproducibility command will be:

```bash
bash scripts/reproduce.sh
```

## Citation

The project is inspired by *Remember the Decision, Not the Description: A Rate-Distortion Framework for Agent Memory*. Full bibliographic metadata will be added to the final report.

