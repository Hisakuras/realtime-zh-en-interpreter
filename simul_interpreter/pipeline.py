from __future__ import annotations
import asyncio
import time
from pathlib import Path
from .config import Settings
from .events import AudioChunk, Segment, Translation, SpokenAudio, Stats, EventBus
from .registry import create, load_plugins
from .vad import segment_audio

class Pipeline:
    def __init__(self, cfg: Settings, log=print):
        self.cfg = cfg
        self.log = log
        self.bus = EventBus()
        self.audio_q: asyncio.Queue = asyncio.Queue(maxsize=64)
        self.trans_q: asyncio.Queue = asyncio.Queue(maxsize=32)
        self.tts_q: asyncio.Queue = asyncio.Queue(maxsize=16)
        self.context: list[tuple[str, str]] = []
        self.stats = Stats()
        self._pending = 0   # 尚未完成的 翻译+TTS 任务数
        self.plugins = load_plugins()
        self.asr = create("asr", cfg.asr.provider, cfg)
        self.translator = create("translator", cfg.translator.provider, cfg)
        self.tts = create("tts", cfg.tts.provider, cfg) if cfg.tts.enabled else None
        self.overlay = None
        self.recorder = None

    async def setup(self):
        from .output.obs import OBSOverlay
        from .output.recorder import Recorder
        from .output.window import TkWindow
        if self.cfg.output.sse:
            self.overlay = OBSOverlay(self.cfg, self.bus, self.log)
        if self.cfg.output.recorder:
            self.recorder = Recorder(self.cfg, self.bus, Path(self.cfg.output_dir))
        if self.cfg.output.window:
            TkWindow(self.bus)

    def _push_audio(self, chunk) -> None:
        """音频队列满时丢弃最旧块，避免回调线程抛出 QueueFull。"""
        if self.audio_q.full():
            try:
                self.audio_q.get_nowait()
            except Exception:
                pass
        try:
            self.audio_q.put_nowait(chunk)
        except Exception:
            pass

    async def _iter_audio(self):
        while True:
            item = await self.audio_q.get()
            if item is None:      # 文件输入结束哨兵
                return
            yield item

    async def _audio_mic(self):
        import sounddevice as sd
        loop = asyncio.get_running_loop()
        rate, channels = self.cfg.audio.rate, self.cfg.audio.channels
        dev = self.cfg.audio.device
        # 部分设备（如 Realtek 立体声混音/USB 麦）不支持 16kHz 单声道，
        # 按设备原生参数打开流，再在回调里降混+重采样到管线要求的格式。
        native_rate, native_ch = rate, channels
        if dev is not None:
            info = sd.query_devices(dev)
            native_rate = int(info["default_samplerate"]) or rate
            native_ch = min(int(info["max_input_channels"]) or channels, 2)
        need_convert = native_rate != rate or native_ch != channels
        import numpy as np
        def cb(indata, frames, t, status):
            ts = loop.time()   # sounddevice 的 CData 时间结构无 inputTime 字段
            if need_convert:
                x = np.frombuffer(indata, dtype="int16").reshape(-1, native_ch).astype(np.float32)
                if native_ch != channels:
                    x = x.mean(axis=1)
                if native_rate != rate:
                    n = max(1, int(len(x) * rate / native_rate))
                    x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
                pcm = np.asarray(x, dtype="int16").tobytes()
            else:
                pcm = bytes(indata)
            loop.call_soon_threadsafe(self._push_audio, AudioChunk(pcm, ts))
        stream = sd.RawInputStream(
            samplerate=native_rate, blocksize=self.cfg.audio.blocksize, dtype="int16",
            channels=native_ch, device=dev,
            latency=self.cfg.audio.latency, callback=cb,
        )
        self.log(f"[mic] 录音已启动 rate={rate} device={dev} native={native_rate}/{native_ch} convert={need_convert}")
        with stream:
            await asyncio.Event().wait()

    async def _audio_file(self):
        import soundfile as sf
        path = Path(self.cfg.input_file)
        if not path.exists():
            raise FileNotFoundError(path)
        info = sf.info(str(path))
        if info.samplerate != self.cfg.audio.rate:
            raise ValueError(f"输入文件采样率 {info.samplerate}，需要 {self.cfg.audio.rate}Hz（先用 ffmpeg 转换）")
        ts = 0.0
        with sf.SoundFile(str(path)) as f:
            for block in f.blocks(blocksize=self.cfg.audio.blocksize, dtype="int16"):
                await self.audio_q.put(AudioChunk(block.tobytes(), ts))
                ts += len(block) / self.cfg.audio.rate
                await asyncio.sleep(0)
        self.log(f"[file] 音频读取完毕 {path} ({ts:.1f}s)")
        await asyncio.sleep(2)                # 留时间处理尾部静音端点
        await self.audio_q.put(None)
        await asyncio.Event().wait()

    async def _segment(self):
        try:
            async for seg in segment_audio(self._iter_audio(), self.cfg.vad, self.asr, self.cfg.audio.rate):
                await self.bus.publish(seg)
                if seg.is_final and seg.text.strip():
                    self._pending += 1
                    await self.trans_q.put(seg)
        except StopAsyncIteration:
            pass

    async def _translate(self):
        last_emit = 0.0
        while True:
            seg = await self.trans_q.get()
            t0 = time.perf_counter()
            parts: list[str] = []
            try:
                async for delta in self.translator.translate(seg.text, self.context):
                    parts.append(delta)
                    now = time.perf_counter()
                    if now - last_emit > 0.05:
                        last_emit = now
                        await self.bus.publish(Translation(seg.id, "".join(parts), False, seg.text))
                text = "".join(parts).strip()
            except Exception as exc:
                self.log(f"[translator] 错误: {exc}")
                self.stats.errors += 1
                self._pending -= 1
                continue
            self.stats.translate_ms += (time.perf_counter() - t0) * 1000
            self.stats.asr_ms += 0
            self.stats.segments += 1
            await self.bus.publish(Translation(seg.id, text, True, seg.text))
            if text:
                self.context.append((seg.text, text))
                self.context = self.context[-self.cfg.translator.context_turns:]
            if self.tts and text:
                await self.tts_q.put(text)
            else:
                self._pending -= 1
            if self.stats.segments % 10 == 0:
                self.log(f"[stats] 段数={self.stats.segments} 翻译均耗时={self.stats.translate_ms/max(1,self.stats.segments):.0f}ms")

    async def _speak(self):
        import numpy as np
        import sounddevice as sd
        while True:
            text = await self.tts_q.get()
            t0 = time.perf_counter()
            try:
                pcm = await self.tts.synthesize(text)
            except Exception as exc:
                self.log(f"[tts] 错误: {exc}")
                self.stats.errors += 1
                self._pending -= 1
                continue
            self.stats.tts_ms += (time.perf_counter() - t0) * 1000
            if not pcm:
                self._pending -= 1
                continue
            await self.bus.publish(SpokenAudio(text, pcm))
            def play():
                sd.play(np.frombuffer(pcm, dtype="int16"), self.cfg.audio.rate)
                sd.wait()
            try:
                await asyncio.to_thread(play)
            except Exception as exc:
                self.log(f"[play] 错误: {exc}")
            finally:
                self._pending -= 1

    async def run(self):
        await self.setup()
        producer = self._audio_mic if self.cfg.mode == "mic" else self._audio_file
        tasks = [
            asyncio.create_task(producer(), name="audio"),
            asyncio.create_task(self._segment(), name="segment"),
            asyncio.create_task(self._translate(), name="translate"),
        ]
        if self.tts:
            tasks.append(asyncio.create_task(self._speak(), name="tts"))
        self.log(f"[pipeline] mode={self.cfg.mode} asr={self.cfg.asr.provider}/{self.asr.device} "
                 f"llm={self.cfg.translator.model} tts={self.cfg.tts.provider if self.tts else 'off'} "
                 f"plugins={self.plugins}")
        try:
            _done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            # 文件模式：等待所有翻译/TTS 完成后再退出
            for _ in range(600):
                if self._pending == 0:
                    break
                await asyncio.sleep(0.1)
            for t in _done:
                if t.cancelled():
                    continue
                exc = t.exception()
                if exc:
                    self.log(f"[task:{t.get_name()}] 异常: {type(exc).__name__}: {exc}")
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        except (KeyboardInterrupt, asyncio.CancelledError):
            pass
        finally:
            for t in tasks: t.cancel()
            if self.recorder: self.recorder.close()
            if self.overlay: self.overlay.stop()
