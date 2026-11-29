from __future__ import annotations
import asyncio
import numpy as np
from ..config import Settings
from ..registry import register
from .base import TTSProvider

@register("tts", "qwen3")
class Qwen3TTS(TTSProvider):
    """Qwen3-TTS 1.7B/0.6B CustomVoice provider（最大质量配置）。"""
    def __init__(self, cfg: Settings):
        import torch
        from qwen_tts import Qwen3TTSModel
        self.cfg = cfg.tts
        dtype = getattr(torch, self.cfg.qwen_dtype, torch.float16)
        self.model = Qwen3TTSModel.from_pretrained(
            self.cfg.qwen_model,
            device_map=self.cfg.qwen_device_map,
            dtype=dtype,
        )

    async def synthesize(self, text: str) -> bytes:
        def run():
            wavs, sr = self.model.generate_custom_voice(
                text=text,
                language=self.cfg.qwen_language,
                speaker=self.cfg.qwen_speaker,
                instruct=self.cfg.qwen_instruct,
                do_sample=False,
            )
            y = np.asarray(wavs[0], dtype=np.float32)
            if sr != 16000:
                import librosa
                y = librosa.resample(y, orig_sr=sr, target_sr=16000)
            return (np.clip(y, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
        return await asyncio.to_thread(run)
