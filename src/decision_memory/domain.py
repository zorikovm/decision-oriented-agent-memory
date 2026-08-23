from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterable
import re

import numpy as np


TOPICS: dict[str, tuple[str, ...]] = {
    "billing": ("invoice payment refund", "charge receipt balance"),
    "security": ("access password audit", "permission login threat"),
    "deployment": ("release build server", "version rollout container"),
    "analytics": ("metric dashboard report", "chart statistic trend"),
    "storage": ("file archive backup", "folder snapshot capacity"),
    "network": ("connection gateway packet", "latency route socket"),
    "collaboration": ("team message calendar", "comment meeting workspace"),
    "account": ("profile subscription member", "identity plan organization"),
}

RULE_ALIASES: tuple[tuple[str, ...], ...] = (
    ("amber", "ochre", "saffron"),
    ("cedar", "willow", "birch"),
    ("comet", "nova", "meteor"),
    ("sonata", "fugue", "rondo"),
)

TEMPLATES: dict[str, tuple[str, ...]] = {
    "train": (
        "Request from the {topic} workspace: {phrase}. The routing marker is {cue}.",
        "Inside the {topic} project, we observed {phrase}. Use workflow tag {cue}.",
        "A {topic} ticket mentions {phrase}; its operational label reads {cue}.",
        "The {topic} queue reports {phrase}. Its handling code is {cue}.",
    ),
    "validation": (
        "For the {topic} desk, the issue concerns {phrase}. Marker: {cue}.",
        "Incoming {topic} case about {phrase}; dispatch label {cue}.",
    ),
    "test": (
        "The {topic} unit needs help with {phrase}. The attached signal says {cue}.",
        "Please route this {topic} matter involving {phrase}; badge {cue}.",
    ),
}

ACTIONS = ("inspect", "escalate", "delegate", "resolve")


@dataclass(frozen=True)
class Situation:
    episode: int
    step: int
    text: str
    topic: int
    rule: int
    true_action: int
    feedback_action: int


def render_text(topic: int, rule: int, split: str, rng: np.random.Generator) -> str:
    topic_name = tuple(TOPICS)[topic]
    phrase = TOPICS[topic_name][int(rng.integers(len(TOPICS[topic_name])))]
    cue = RULE_ALIASES[rule][int(rng.integers(len(RULE_ALIASES[rule])))]
    template = TEMPLATES[split][int(rng.integers(len(TEMPLATES[split])))]
    return template.format(topic=topic_name, phrase=phrase, cue=cue)


def all_training_texts() -> list[str]:
    """Exhaustive training vocabulary without validation/test templates."""
    texts: list[str] = []
    for topic, rule, phrase_id, cue_id, template_id in product(
        range(len(TOPICS)),
        range(len(RULE_ALIASES)),
        range(2),
        range(3),
        range(len(TEMPLATES["train"])),
    ):
        topic_name = tuple(TOPICS)[topic]
        texts.append(
            TEMPLATES["train"][template_id].format(
                topic=topic_name,
                phrase=TOPICS[topic_name][phrase_id],
                cue=RULE_ALIASES[rule][cue_id],
            )
        )
    return texts


def generate_episode(
    *,
    episode: int,
    n_steps: int,
    alignment: float,
    feedback_noise: float,
    split: str,
    seed: int,
) -> list[Situation]:
    """Generate a contextual-bandit episode with a fresh rule/action mapping.

    `alignment=1` makes topic perfectly predict the rule. At `alignment=0`,
    topic and rule are independent. Feedback may be corrupted, while evaluation
    can still use `true_action`.
    """
    if not 0.0 <= alignment <= 1.0:
        raise ValueError("alignment must be in [0, 1]")
    if not 0.0 <= feedback_noise <= 1.0:
        raise ValueError("feedback_noise must be in [0, 1]")
    if split not in TEMPLATES:
        raise ValueError(f"unknown split: {split}")

    rng = np.random.default_rng(seed)
    mapping = rng.permutation(len(ACTIONS))
    situations: list[Situation] = []
    for step in range(n_steps):
        topic = int(rng.integers(len(TOPICS)))
        if rng.random() < alignment:
            rule = topic % len(ACTIONS)
        else:
            rule = int(rng.integers(len(ACTIONS)))
        true_action = int(mapping[rule])
        feedback_action = true_action
        if rng.random() < feedback_noise:
            alternatives = [a for a in range(len(ACTIONS)) if a != true_action]
            feedback_action = int(rng.choice(alternatives))
        situations.append(
            Situation(
                episode=episode,
                step=step,
                text=render_text(topic, rule, split, rng),
                topic=topic,
                rule=rule,
                true_action=true_action,
                feedback_action=feedback_action,
            )
        )
    return situations


def iter_texts(situations: Iterable[Situation]) -> list[str]:
    return [item.text for item in situations]


def ablate_text(text: str, topic: int, rule: int, mode: str) -> str:
    """Remove one causal feature family while preserving sentence structure."""
    if mode == "none":
        return text
    if mode == "topic":
        topic_name = tuple(TOPICS)[topic]
        tokens = {topic_name}
        for phrase in TOPICS[topic_name]:
            tokens.update(phrase.split())
    elif mode == "cue":
        tokens = set(RULE_ALIASES[rule])
    else:
        raise ValueError(f"unknown text ablation: {mode}")
    pattern = re.compile(r"\b(" + "|".join(sorted(map(re.escape, tokens), key=len, reverse=True)) + r")\b", re.IGNORECASE)
    return pattern.sub("masked", text)
