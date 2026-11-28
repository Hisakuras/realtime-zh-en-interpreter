from __future__ import annotations
from abc import ABC, abstractmethod
from typing import AsyncIterator, Sequence

class TranslatorProvider(ABC):
    @abstractmethod
    async def translate(self, text: str, context: Sequence[tuple[str, str]]) -> AsyncIterator[str]:
        """输入中文和上下文，流式 yield 英文片段."""
