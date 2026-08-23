import pytest

from lifelong_memory.memory import NoMemory, RecencyMemory
from lifelong_memory.types import Experience, Query


def item(index: int) -> Experience:
    return Experience(observation=f"observation {index}", action=index, feedback=1.0)


def test_recency_respects_capacity_and_retrieval_budget() -> None:
    memory = RecencyMemory(capacity=3, retrieval_k=2)
    for index in range(5):
        memory.write(item(index))

    retrieved = memory.retrieve(Query("query"))
    assert len(memory) == 3
    assert [experience.action for experience in retrieved] == [3, 4]


def test_no_memory_is_empty() -> None:
    memory = NoMemory()
    memory.write(item(0))
    assert memory.retrieve(Query("query")) == []


def test_invalid_budget_is_rejected() -> None:
    with pytest.raises(ValueError):
        RecencyMemory(capacity=2, retrieval_k=3)

