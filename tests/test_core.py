import asyncio
import pytest
from simul_interpreter.config import load_settings
from simul_interpreter.events import EventBus, Segment, Translation
from simul_interpreter.registry import REGISTRY, create, register

def test_config_profile_and_env(monkeypatch):
    monkeypatch.setenv("SI_ASR__DEVICE", "cpu")
    cfg = load_settings("lowcost")
    assert cfg.asr.device == "cpu"          # 环境变量覆盖 YAML
    assert cfg.tts.enabled is False          # lowcost.yaml 生效
    assert cfg.mode == "mic"                 # default.yaml 生效

def test_registry_custom_plugin():
    @register("tts", "test_dummy")
    class Dummy:
        pass
    assert isinstance(create("tts", "test_dummy"), Dummy)

def test_event_bus_delivers():
    async def run():
        bus = EventBus()
        q = bus.subscribe(Segment, Translation)
        await bus.publish(Segment(1, "你好", True, 0, 1))
        await bus.publish(Translation(1, "Hello", True, "你好"))
        events = [await q.get(), await q.get()]
        assert events[0].text == "你好" and events[1].text == "Hello"
    asyncio.run(run())
