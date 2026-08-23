# Hypotheses and predictions

Freeze this document before the confirmatory runs. Distinguish preregistered hypotheses from exploratory observations.

## H1: decision-oriented retrieval under misalignment

**Claim.** Under a fixed budget, decision-oriented memory outperforms semantic and recency baselines when semantic similarity is weakly or negatively related to decision utility.

**Prediction.** The largest positive difference appears in the misaligned regime:

`score(decision) - score(semantic) > 0`.

**Falsification.** The confidence interval contains only practically negligible effects, or the semantic baseline performs better under properly matched budgets.

## H2: disappearing advantage under alignment

**Claim.** When semantic similarity is a reliable proxy for utility, decision-oriented memory has little or no advantage over semantic retrieval.

**Purpose.** This is a boundary condition, not a failed version of H1.

## H3: additional hypothesis

TODO: state one mechanism-level hypothesis, its directional prediction, falsification criterion, and the ablation that isolates it.

Candidate: the decision method's advantage is non-monotonic in memory size because larger budgets reduce destructive interference for every method.

