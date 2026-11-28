from __future__ import annotations
import asyncio
import subprocess
import tempfile
from pathlib import Path
from ..config import Settings
from ..registry import register
from .base import TTSProvider

@register("tts", "sapi")
class SAPITTS(TTSProvider):
    """Windows 离线 TTS（System.Speech），无需联网，延迟约 0.5s。"""
    def __init__(self, cfg: Settings):
        self.cfg = cfg.tts

    def _synth(self, text: str) -> bytes:
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "tts.wav"
            ps = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f'$s.SelectVoice("{self.cfg.voice}"); '
                f'$s.SetOutputToWaveFile("{wav.as_posix()}"); '
                "$s.Speak([Console]::In.ReadToEnd()); $s.Dispose()"
            )
            subprocess.run(
                ["powershell.exe", "-NoProfile", "-Command", ps],
                input=text, text=True, capture_output=True, timeout=60, check=True,
            )
            p = subprocess.run(
                [self.cfg.ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(wav),
                 "-ar", "16000", "-ac", "1", "-f", "s16le", "pipe:1"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
            )
            if p.returncode != 0:
                raise RuntimeError(p.stderr.decode("utf-8", "ignore")[:300])
            return p.stdout

    async def synthesize(self, text: str) -> bytes:
        return await asyncio.to_thread(self._synth, text)
