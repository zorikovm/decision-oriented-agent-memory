import numpy as np

from decision_memory.retrieval import causal_reliability, predict_action, top_k


def test_top_k_returns_largest_scores() -> None:
    scores = np.asarray([0.1, 0.8, 0.2, 0.7])
    assert top_k(scores, 2).tolist() == [1, 3]


def test_reliability_downweights_disagreeing_memory() -> None:
    similarity = np.asarray(
        [
            [1.0, 0.9, 0.9, 0.9],
            [0.9, 1.0, 0.9, 0.9],
            [0.9, 0.9, 1.0, 0.9],
            [0.9, 0.9, 0.9, 1.0],
        ]
    )
    feedback = np.asarray([1, 1, 1, 2])
    reliability = causal_reliability(similarity, feedback)
    assert reliability[3] < reliability[0]


def test_prediction_uses_feedback_vote() -> None:
    rng = np.random.default_rng(0)
    action = predict_action(
        indices=np.asarray([0, 1, 2]),
        query_decision_similarity=np.asarray([0.9, 0.8, 0.7]),
        feedback=np.asarray([2, 2, 1]),
        n_actions=4,
        temperature=0.2,
        rng=rng,
    )
    assert action == 2
