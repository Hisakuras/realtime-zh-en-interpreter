from __future__ import annotations
import asyncio
import subprocess
from ..config import Settings
from ..registry import register
from .base import TTSProvider

@register("tts", "edge")
class EdgeTTS(TTSProvider):
    def __init__(self, cfg: Settings):
        self.cfg = cfg.tts
    def _decode(self, mp3: bytes) -> bytes:
        p = subprocess.run(
            [self.cfg.ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "mp3", "-i", "pipe:0",
             "-ar", "16000", "-ac", "1", "-f", "s16le", "pipe:1"],
            input=mp3, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
        )
        if p.returncode != 0:
            raise RuntimeError(p.stderr.decode("utf-8", "ignore")[:300])
        return p.stdout
    async def synthesize(self, text: str) -> bytes:
        import edge_tts
        mp3 = bytearray()
        comm = edge_tts.Communicate(text, self.cfg.voice, rate=self.cfg.rate)
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                mp3.extend(chunk["data"])
        if not mp3:
            return b""
        return await asyncio.to_thread(self._decode, bytes(mp3))
