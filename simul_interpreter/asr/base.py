from __future__ import annotations
from abc import ABC, abstractmethod

class ASRProvider(ABC):
    @abstractmethod
    async def transcribe(self, pcm: bytes) -> str:
        """输入 16kHz int16 PCM，输出中文文本."""
