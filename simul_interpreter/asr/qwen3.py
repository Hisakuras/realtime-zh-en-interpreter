from __future__ import annotations
import asyncio
import numpy as np
from ..config import Settings
from ..registry import register
from .base import ASRProvider

@register("asr", "qwen3")
class Qwen3ASR(ASRProvider):
    """Qwen3-ASR 1.7B/0.6B provider（最大精度配置）。"""
    def __init__(self, cfg: Settings):
        import torch
        from qwen_asr import Qwen3ASRModel
        self.cfg = cfg.asr
        self.device = self.cfg.qwen_device_map or "cuda"
        dtype = getattr(torch, self.cfg.qwen_dtype, torch.float16)
        self.model = Qwen3ASRModel.from_pretrained(
            self.cfg.model_path or self.cfg.model,
            dtype=dtype,
            device_map=self.cfg.qwen_device_map,
            max_inference_batch_size=1,
            max_new_tokens=256,
        )

    @staticmethod
    def _lang(name: str | None) -> str:
        aliases = {"zh": "Chinese", "zh-cn": "Chinese", "cn": "Chinese",
                   "en": "English", "en-us": "English", "yue": "Cantonese"}
        name = (name or "Chinese").strip()
        return aliases.get(name.lower(), name)

    async def transcribe(self, pcm: bytes) -> str:
        if len(pcm) < 1600:
            return ""
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        def run():
            results = self.model.transcribe(
                audio=(audio, 16000),
                language=self._lang(self.cfg.language),
            )
            return results[0].text.strip() if results else ""
        return await asyncio.to_thread(run)
