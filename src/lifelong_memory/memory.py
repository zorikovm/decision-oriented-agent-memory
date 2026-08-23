from abc import ABC, abstractmethod
from collections import deque

from .types import Experience, Query


class Memory(ABC):
    """Common interface required for budget-matched comparisons."""

    def __init__(self, capacity: int, retrieval_k: int) -> None:
        if capacity < 0 or retrieval_k < 0:
            raise ValueError("Memory budgets must be non-negative")
        if retrieval_k > capacity:
            raise ValueError("retrieval_k cannot exceed capacity")
        self.capacity = capacity
        self.retrieval_k = retrieval_k

    @abstractmethod
    def write(self, experience: Experience) -> None:
        raise NotImplementedError

    @abstractmethod
    def retrieve(self, query: Query) -> list[Experience]:
        raise NotImplementedError

    @abstractmethod
    def __len__(self) -> int:
        raise NotImplementedError


class NoMemory(Memory):
    def __init__(self) -> None:
        super().__init__(capacity=0, retrieval_k=0)

    def write(self, experience: Experience) -> None:
        return None

    def retrieve(self, query: Query) -> list[Experience]:
        return []

    def __len__(self) -> int:
        return 0


class RecencyMemory(Memory):
    def __init__(self, capacity: int, retrieval_k: int) -> None:
        super().__init__(capacity, retrieval_k)
        self._items: deque[Experience] = deque(maxlen=capacity)

    def write(self, experience: Experience) -> None:
        self._items.append(experience)

    def retrieve(self, query: Query) -> list[Experience]:
        return list(self._items)[-self.retrieval_k :]

    def __len__(self) -> int:
        return len(self._items)


class SemanticMemory(Memory):
    """TODO: retrieve by frozen text-encoder similarity."""

    def write(self, experience: Experience) -> None:
        raise NotImplementedError

    def retrieve(self, query: Query) -> list[Experience]:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError


class DecisionMemory(Memory):
    """TODO: rank experiences by estimated effect on the agent's action distribution."""

    def write(self, experience: Experience) -> None:
        raise NotImplementedError

    def retrieve(self, query: Query) -> list[Experience]:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

