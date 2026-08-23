# Frozen experiment protocol

## 1. Environment

TODO: specify the text generation process, latent rules, action space, feedback, episode boundaries, and the exact intervention controlling similarity-utility alignment.

The two regimes must differ only in the intended coupling. Match vocabulary, episode length, action frequencies, and rule frequencies unless one is an explicitly studied factor.

## 2. Unit of experience

Default candidate: `(observation, chosen action, feedback, optional inferred rule)` from one step. Justify any aggregation across steps.

## 3. Budgets

- Storage capacity `B`: TODO
- Retrieved items `k`: TODO
- Token budget after serialization: TODO
- Training and inference compute: matched or reported separately

## 4. Data splits

Generate disjoint train, validation, and test seeds. Tune only on validation. Do not change the environment or primary metric after observing test results.

## 5. Metrics

- Primary: TODO (accuracy, success rate, or normalized return)
- Paired method difference on identical episodes
- Bootstrap 95% confidence interval across seeds/episodes
- Retrieval utility and oracle regret
- Runtime and peak memory

## 6. Required controls

- No-memory lower bound
- Recency baseline
- Semantic retrieval baseline
- Oracle-utility diagnostic
- Shuffled-utility ablation
- Equalized prompt/token budget

## 7. Decision rule

TODO: define the smallest effect considered scientifically meaningful before the main run.

