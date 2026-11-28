from __future__ import annotations
import asyncio
import subprocess
from openai import OpenAI
from ..config import Settings
from ..registry import register
from .base import TTSProvider

@register("tts", "openai")
class OpenAITTS(TTSProvider):
    def __init__(self, cfg: Settings):
        self.cfg = cfg.tts
        self.client = OpenAI(api_key=self.cfg.openai_api_key or "EMPTY", base_url=self.cfg.openai_base_url)
    def _decode(self, data: bytes) -> bytes:
        p = subprocess.run(
            [self.cfg.ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "wav", "-i", "pipe:0",
             "-ar", "16000", "-ac", "1", "-f", "s16le", "pipe:1"],
            input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
        )
        if p.returncode != 0:
            raise RuntimeError(p.stderr.decode("utf-8", "ignore")[:300])
        return p.stdout
    async def synthesize(self, text: str) -> bytes:
        def run():
            with self.client.audio.speech.with_streaming_response.create(
                model=self.cfg.openai_model, voice=self.cfg.openai_voice,
                input=text, response_format="wav",
            ) as resp:
                return resp.read()
        raw = await asyncio.to_thread(run)
        return await asyncio.to_thread(self._decode, raw)
