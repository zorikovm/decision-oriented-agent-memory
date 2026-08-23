from dataclasses import dataclass
from typing import Literal

from .types import Query

Regime = Literal["aligned", "misaligned"]


@dataclass(frozen=True)
class Step:
    query: Query
    correct_action: int


class ControlledTextEnvironment:
    """Synthetic sequential text environment with controllable similarity/utility coupling."""

    def __init__(self, regime: Regime, seed: int) -> None:
        if regime not in ("aligned", "misaligned"):
            raise ValueError(f"Unknown regime: {regime}")
        self.regime = regime
        self.seed = seed

    def generate(self, n_episodes: int) -> list[list[Step]]:
        """TODO: generate deterministic episodes from the frozen environment specification."""
        raise NotImplementedError

