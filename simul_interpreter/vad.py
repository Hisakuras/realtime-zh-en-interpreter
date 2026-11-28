from __future__ import annotations
import asyncio
from typing import AsyncIterator
from .events import AudioChunk, Segment

def frame_rms(pcm: bytes) -> float:
    """计算 int16 音频帧的 RMS，用于滤除底噪（幻听的主要来源）。"""
    import numpy as np
    x = np.frombuffer(pcm, dtype=np.int16)
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))

async def segment_audio(
    chunks: AsyncIterator[AudioChunk], vad_cfg, asr, rate: int
) -> AsyncIterator[Segment]:
    """VAD 端点检测切句；说话中定期给 partial，静音端点给 final。"""
    seg_id = 0
    if not vad_cfg.enabled:
        buf = bytearray(); start = 0.0
        async for ch in chunks:
            if not start: start = ch.ts
            buf.extend(ch.pcm)
            if len(buf) >= rate * 2 * 2:  # 2 秒定长回退
                text = await asr.transcribe(bytes(buf))
                yield Segment(seg_id, text, True, start, ch.ts)
                seg_id += 1; buf.clear(); start = 0.0
        if buf:
            text = await asr.transcribe(bytes(buf))
            yield Segment(seg_id, text, True, start, start + len(buf) / rate / 2)
        return

    import webrtcvad
    detector = webrtcvad.Vad(vad_cfg.aggressiveness)
    frame_bytes = int(rate * 2 * vad_cfg.frame_ms / 1000)
    pending = bytearray()
    buf = bytearray()
    in_speech = False
    silence_ms = 0
    speech_ms = 0
    seg_start = 0.0
    last_partial = 0.0

    async for ch in chunks:
        pending.extend(ch.pcm)
        while len(pending) >= frame_bytes:
            frame = bytes(pending[:frame_bytes])
            del pending[:frame_bytes]
            try:
                is_speech = detector.is_speech(frame, rate)
            except Exception:
                is_speech = True
            if frame_rms(frame) < vad_cfg.energy_threshold:
                is_speech = False
            if is_speech:
                if not in_speech:
                    in_speech = True
                    silence_ms = 0; speech_ms = 0
                    buf.clear(); seg_start = ch.ts
                    last_partial = ch.ts
                buf.extend(frame)
                speech_ms += vad_cfg.frame_ms
                silence_ms = 0
            elif in_speech:
                buf.extend(frame)
                silence_ms += vad_cfg.frame_ms
                if silence_ms >= vad_cfg.min_silence_ms or speech_ms >= vad_cfg.max_speech_ms:
                    if speech_ms - silence_ms >= vad_cfg.min_speech_ms:
                        text = await asr.transcribe(bytes(buf))
                        yield Segment(seg_id, text, True, seg_start, ch.ts)
                        seg_id += 1
                    in_speech = False
                    buf.clear()
        # 说话过程中的 partial（只更新字幕，不触发 TTS）
        if in_speech and ch.ts - last_partial >= vad_cfg.partial_interval_ms / 1000.0:
            last_partial = ch.ts
            if len(buf) >= rate * 2 * 0.4:
                text = await asr.transcribe(bytes(buf))
                if text:
                    yield Segment(seg_id, text, False, seg_start, ch.ts)
    # 输入结束但仍在说话：冲刷剩余音频
    if in_speech and len(buf) >= rate * 2 * 0.3:
        text = await asr.transcribe(bytes(buf))
        yield Segment(seg_id, text, True, seg_start, seg_start + len(buf) / rate / 2)
