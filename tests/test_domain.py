import numpy as np

from decision_memory.domain import ablate_text, generate_episode


def test_episode_is_reproducible() -> None:
    first = generate_episode(episode=0, n_steps=20, alignment=0.5, feedback_noise=0.1, split="test", seed=7)
    second = generate_episode(episode=0, n_steps=20, alignment=0.5, feedback_noise=0.1, split="test", seed=7)
    assert first == second


def test_fresh_mapping_prevents_global_action_shortcut() -> None:
    actions = []
    for seed in range(100):
        episode = generate_episode(episode=seed, n_steps=1, alignment=1.0, feedback_noise=0.0, split="train", seed=seed)
        actions.append(episode[0].true_action)
    counts = np.bincount(actions, minlength=4)
    assert np.all(counts > 10)


def test_clean_feedback_matches_truth() -> None:
    episode = generate_episode(episode=0, n_steps=100, alignment=0.0, feedback_noise=0.0, split="train", seed=5)
    assert all(item.feedback_action == item.true_action for item in episode)


def test_text_ablation_removes_only_requested_feature() -> None:
    item = generate_episode(episode=0, n_steps=1, alignment=1.0, feedback_noise=0.0, split="test", seed=4)[0]
    topic_masked = ablate_text(item.text, item.topic, item.rule, "topic")
    cue_masked = ablate_text(item.text, item.topic, item.rule, "cue")
    assert topic_masked != item.text and cue_masked != item.text
    assert "masked" in topic_masked and "masked" in cue_masked
