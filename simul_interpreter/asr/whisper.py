from __future__ import annotations
import asyncio
import os
import importlib.util
from pathlib import Path
import numpy as np
from ..config import Settings
from ..registry import register
from .base import ASRProvider

def _prepare_cuda_dlls() -> None:
    """Windows 下 ctranslate2 wheel 不含 CUDA 运行库，注册 nvidia-* 的 bin 目录。"""
    if os.name != "nt":
        return
    for mod in ("nvidia.cublas", "nvidia.cudnn"):
        try:
            spec = importlib.util.find_spec(mod)
        except Exception:
            spec = None
        if spec and spec.submodule_search_locations:
            bindir = Path(spec.submodule_search_locations[0]) / "bin"
            if bindir.is_dir():
                os.add_dll_directory(str(bindir))
                os.environ["PATH"] = str(bindir) + os.pathsep + os.environ["PATH"]

@register("asr", "faster_whisper")
class FasterWhisperASR(ASRProvider):
    def __init__(self, cfg: Settings):
        _prepare_cuda_dlls()
        from faster_whisper import WhisperModel
        self.cfg = cfg.asr
        self.model = None
        self.device = self.cfg.device
        self.compute_type = self.cfg.compute_type
        try:
            self.model = WhisperModel(
                self.cfg.model_path or self.cfg.model,
                device=self.device,
                compute_type=self.compute_type,
            )
        except Exception as exc:
            print(f"[ASR] GPU 初始化失败({exc})，回退 CPU/int8")
            self.device, self.compute_type = "cpu", "int8"
            self.model = WhisperModel(
                self.cfg.model_path or self.cfg.model,
                device="cpu", compute_type="int8",
            )

    def _to_cpu(self):
        if self.device != "cpu":
            print("[ASR] CUDA 运行库缺失，切换 CPU/int8")
            from faster_whisper import WhisperModel
            self.device, self.compute_type = "cpu", "int8"
            self.model = WhisperModel(self.cfg.model_path or self.cfg.model, device="cpu", compute_type="int8")

    async def transcribe(self, pcm: bytes) -> str:
        if len(pcm) < 1600:
            return ""
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        def run():
            segments, _info = self.model.transcribe(
                audio,
                language=self.cfg.language,
                beam_size=self.cfg.beam_size,
                vad_filter=False,
                condition_on_previous_text=self.cfg.condition_on_previous_text,
                no_speech_threshold=self.cfg.no_speech_threshold,
                log_prob_threshold=self.cfg.log_prob_threshold,
                compression_ratio_threshold=self.cfg.compression_ratio_threshold,
            )
            return "".join(s.text for s in segments).strip()
        try:
            return await asyncio.to_thread(run)
        except RuntimeError as exc:
            msg = str(exc).lower()
            if self.device != "cpu" and any(k in msg for k in ("cublas", "cudnn", "cuda", "dll")):
                self._to_cpu()
                return await asyncio.to_thread(run)
            raise
