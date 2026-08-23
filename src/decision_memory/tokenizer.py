from __future__ import annotations

import re
from dataclasses import dataclass

import torch


TOKEN_RE = re.compile(r"[a-z]+|[0-9]+|[^\w\s]", re.IGNORECASE)


@dataclass
class WordTokenizer:
    token_to_id: dict[str, int]
    max_length: int = 40

    PAD = "[PAD]"
    CLS = "[CLS]"
    UNK = "[UNK]"

    @classmethod
    def build(cls, texts: list[str], max_length: int = 40) -> "WordTokenizer":
        vocab = sorted({tok.lower() for text in texts for tok in TOKEN_RE.findall(text)})
        token_to_id = {cls.PAD: 0, cls.CLS: 1, cls.UNK: 2}
        token_to_id.update({token: i + 3 for i, token in enumerate(vocab)})
        return cls(token_to_id=token_to_id, max_length=max_length)

    @property
    def pad_id(self) -> int:
        return self.token_to_id[self.PAD]

    def encode(self, text: str) -> list[int]:
        ids = [self.token_to_id[self.CLS]]
        ids.extend(self.token_to_id.get(tok.lower(), self.token_to_id[self.UNK]) for tok in TOKEN_RE.findall(text))
        ids = ids[: self.max_length]
        return ids + [self.pad_id] * (self.max_length - len(ids))

    def batch_encode(self, texts: list[str]) -> torch.Tensor:
        return torch.tensor([self.encode(text) for text in texts], dtype=torch.long)

    def state_dict(self) -> dict[str, object]:
        return {"token_to_id": self.token_to_id, "max_length": self.max_length}

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> "WordTokenizer":
        return cls(token_to_id=dict(state["token_to_id"]), max_length=int(state["max_length"]))
