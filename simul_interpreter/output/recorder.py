from __future__ import annotations
import asyncio
import json
import wave
from pathlib import Path
from ..events import Translation, SpokenAudio

class Recorder:
    def __init__(self, cfg, bus, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl = (out_dir / "subtitles.jsonl").open("w", encoding="utf-8")
        self.wav = wave.open(str(out_dir / "speech.wav"), "wb")
        self.wav.setnchannels(1); self.wav.setsampwidth(2); self.wav.setframerate(16000)
        q = bus.subscribe(Translation, SpokenAudio)
        asyncio.create_task(self._run(q))

    async def _run(self, q: asyncio.Queue):
        while True:
            e = await q.get()
            if isinstance(e, Translation) and e.is_final:
                await asyncio.to_thread(self._write_json, e)
            elif isinstance(e, SpokenAudio) and e.pcm:
                await asyncio.to_thread(self.wav.writeframes, e.pcm)

    def _write_json(self, e: Translation):
        self.jsonl.write(json.dumps({"seg_id": e.seg_id, "zh": e.source_text, "en": e.text}, ensure_ascii=False) + "\n")
        self.jsonl.flush()

    def close(self):
        self.jsonl.close(); self.wav.close()
