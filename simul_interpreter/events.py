from __future__ import annotations
import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass, field

@dataclass
class AudioChunk:
    pcm: bytes
    ts: float = field(default_factory=time.time)

@dataclass
class Segment:
    id: int
    text: str
    is_final: bool
    start: float
    end: float

@dataclass
class Translation:
    seg_id: int
    text: str
    is_final: bool
    source_text: str = ""

@dataclass
class SpokenAudio:
    text: str
    pcm: bytes

@dataclass
class Stats:
    asr_ms: float = 0.0
    translate_ms: float = 0.0
    tts_ms: float = 0.0
    segments: int = 0
    errors: int = 0

class EventBus:
    """极简 asyncio 事件总线：插件通过 subscribe 接入，不修改主流程。"""
    def __init__(self, maxsize: int = 64):
        self._subs: dict[type, list[asyncio.Queue]] = defaultdict(list)
        self._callbacks: dict[type, list] = defaultdict(list)
        self._maxsize = maxsize

    def subscribe(self, *event_types: type, callback=None) -> asyncio.Queue | None:
        """订阅事件：返回队列供 async 消费者使用；传 callback 则事件到达时同步调用。"""
        if callback is not None:
            for t in event_types:
                self._callbacks[t].append(callback)
            return None
        q: asyncio.Queue = asyncio.Queue(maxsize=self._maxsize)
        for t in event_types:
            self._subs[t].append(q)
        return q

    async def publish(self, event) -> None:
        for cb in self._callbacks.get(type(event), []):
            cb(event)
        for q in self._subs.get(type(event), []):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            await q.put(event)
