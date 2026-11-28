import asyncio
import json
import types
from simul_interpreter.config import load_settings
from simul_interpreter.translator import OpenAICompatTranslator

async def _collect(gen):
    return "".join([chunk async for chunk in gen])

def test_memory_skips_api(tmp_path):
    mem = tmp_path / "memory.jsonl"
    mem.write_text(json.dumps({"zh": "你好", "en": "Hello"}, ensure_ascii=False) + "\n", encoding="utf-8")
    cfg = load_settings("local")
    cfg.translator.memory_file = str(mem)
    t = OpenAICompatTranslator(cfg)
    calls = []
    class Boom:
        def create(self, **kw):
            calls.append(kw)
            raise AssertionError("memory hit must not call API")
    t.client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=Boom()))
    out = asyncio.run(_collect(t.translate("你好", [])))
    assert out == "Hello"
    assert calls == []

def test_glossary_only_injects_hits(tmp_path):
    glossary = tmp_path / "glossary.txt"
    glossary.write_text("游戏=game\n天气=weather\n", encoding="utf-8")
    cfg = load_settings("local")
    cfg.translator.glossary_file = str(glossary)
    t = OpenAICompatTranslator(cfg)
    captured = []
    chunk = types.SimpleNamespace(choices=[types.SimpleNamespace(delta=types.SimpleNamespace(content="Weather is nice"))])
    class Fake:
        def create(self, **kw):
            captured.append(kw)
            return [chunk]
    t.client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=Fake()))
    out = asyncio.run(_collect(t.translate("今天天气不错", [])))
    prompt = captured[0]["messages"][0]["content"]
    assert "天气=weather" in prompt
    assert "游戏=game" not in prompt
    assert out == "Weather is nice"
