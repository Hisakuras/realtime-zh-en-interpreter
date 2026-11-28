import asyncio
import numpy as np
from simul_interpreter.config import load_settings
from simul_interpreter.events import AudioChunk
from simul_interpreter.vad import frame_rms, segment_audio

class FakeASR:
    def __init__(self):
        self.calls = []
    async def transcribe(self, pcm):
        self.calls.append(pcm)
        return "something"

def test_defaults_disable_context_and_add_energy_gate():
    cfg = load_settings("default")
    assert cfg.asr.condition_on_previous_text is False
    assert cfg.vad.aggressiveness == 3
    assert cfg.vad.min_speech_ms >= 400
    assert cfg.vad.energy_threshold == 200

def test_frame_rms_distinguishes_silence_from_speech():
    quiet = np.zeros(320, dtype=np.int16).tobytes()
    loud = (np.sin(np.linspace(0, 100, 320)) * 4000).astype(np.int16).tobytes()
    assert frame_rms(quiet) == 0.0
    assert frame_rms(loud) > 1000

def test_low_energy_noise_never_reaches_asr():
    cfg = load_settings("default")
    asr = FakeASR()
    async def chunks():
        ts = 0.0
        for _ in range(200):
            yield AudioChunk((np.random.default_rng(1).normal(0, 20, 320)).astype(np.int16).tobytes(), ts)
            ts += 0.01
    out = []
    async def collect():
        async for seg in segment_audio(chunks(), cfg.vad, asr, 16000):
            out.append(seg)
    asyncio.run(collect())
    assert out == []
    assert asr.calls == []
