from __future__ import annotations
import asyncio
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ..config import Settings
from ..registry import register
from .base import TTSProvider


@register("tts", "kokoro")
class KokoroTTS(TTSProvider):
    """Kokoro-82M 离线英文 TTS，RTF≈1.0，显存占用很小。"""

    def __init__(self, cfg: Settings):
        self.cfg = cfg.tts
        self._pipeline = None

    def _load(self):
        if self._pipeline is None:
            from kokoro import KModel, KPipeline
            d = Path(self.cfg.kokoro_model)
            km = KModel(
                repo_id="hexgrad/Kokoro-82M",
                config=str(d / "config.json"),
                model=str(d / "kokoro-v1_0.pth"),
            )
            self._pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", model=km)
        return self._pipeline

    def _synth(self, text: str) -> bytes:
        pipeline = self._load()
        chunks = [np.asarray(a, dtype=np.float32) for _, _, a in pipeline(text, voice=self.cfg.kokoro_voice)]
        if not chunks:
            return b""
        y = np.concatenate(chunks)
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "in.raw"
            out = Path(td) / "out.raw"
            raw.write_bytes(y.tobytes())
            p = subprocess.run(
                [self.cfg.ffmpeg, "-hide_banner", "-loglevel", "error",
                 "-f", "f32le", "-ar", "24000", "-ac", "1", "-i", str(raw),
                 "-ar", "16000", "-ac", "1", "-f", "s16le", str(out)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60,
            )
            if p.returncode != 0:
                raise RuntimeError(p.stderr.decode("utf-8", "ignore")[:300])
            return out.read_bytes()

    async def synthesize(self, text: str) -> bytes:
        return await asyncio.to_thread(self._synth, text)
