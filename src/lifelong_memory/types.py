from dataclasses import dataclass


@dataclass(frozen=True)
class Experience:
    """Atomic unit stored by a memory method."""

    observation: str
    action: int
    feedback: float
    rule_id: str | None = None


@dataclass(frozen=True)
class Query:
    observation: str
    rule_id: str | None = None

