from __future__ import annotations
from abc import ABC, abstractmethod

class TTSProvider(ABC):
    @abstractmethod
    async def synthesize(self, text: str) -> bytes:
        """输入英文文本，输出 16kHz int16 PCM."""
