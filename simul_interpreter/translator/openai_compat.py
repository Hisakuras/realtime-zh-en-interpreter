from __future__ import annotations
import asyncio
import json
from pathlib import Path
from typing import AsyncIterator, Sequence
from openai import OpenAI
from ..config import Settings
from ..registry import register
from .base import TranslatorProvider

@register("translator", "openai_compat")
class OpenAICompatTranslator(TranslatorProvider):
    def __init__(self, cfg: Settings):
        self.cfg = cfg.translator
        self.client = OpenAI(
            api_key=self.cfg.api_key or "EMPTY",
            base_url=self.cfg.base_url,
            timeout=self.cfg.timeout,
        )
        self.glossary: list[tuple[str, str]] = []
        if self.cfg.glossary_file:
            try:
                for line in Path(self.cfg.glossary_file).read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    parts = line.replace("\t", "=").split("=", 1)
                    if len(parts) == 2:
                        self.glossary.append((parts[0].strip(), parts[1].strip()))
            except OSError as exc:
                print(f"[translator] 术语表读取失败: {exc}")
        self.memory_file = Path(self.cfg.memory_file) if self.cfg.memory_file else None
        self.memory: dict[str, str] = {}
        if self.memory_file and self.memory_file.exists():
            try:
                for line in self.memory_file.read_text(encoding="utf-8").splitlines():
                    item = json.loads(line)
                    self.memory[self._key(item["zh"])] = item["en"]
            except Exception as exc:
                print(f"[translator] 翻译记忆读取失败: {exc}")

    @staticmethod
    def _key(text: str) -> str:
        return " ".join(text.split())

    def _remember(self, zh: str, en: str) -> None:
        if not self.memory_file:
            return
        self.memory[self._key(zh)] = en
        try:
            self.memory_file.parent.mkdir(parents=True, exist_ok=True)
            with self.memory_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"zh": zh, "en": en}, ensure_ascii=False) + "\n")
        except OSError as exc:
            print(f"[translator] 翻译记忆写入失败: {exc}")

    async def translate(self, text: str, context: Sequence[tuple[str, str]]) -> AsyncIterator[str]:
        if not text.strip():
            return
        key = self._key(text)
        if key in self.memory:
            yield self.memory[key]
            return

        sys = self.cfg.system_prompt
        hits = [f"{src}={tgt}" for src, tgt in self.glossary if src in text]
        if hits:
            sys += "\nUse these term translations: " + "; ".join(hits)
        messages = [{"role": "system", "content": sys}]
        for zh, en in list(context)[-self.cfg.context_turns:]:
            messages.append({"role": "user", "content": zh})
            messages.append({"role": "assistant", "content": en})
        messages.append({"role": "user", "content": text})
        kwargs = dict(model=self.cfg.model, messages=messages, temperature=self.cfg.temperature, max_tokens=220)
        parts: list[str] = []
        if self.cfg.stream:
            stream = await asyncio.to_thread(self.client.chat.completions.create, **kwargs, stream=True)
            it = iter(stream)
            while True:
                chunk = await asyncio.to_thread(next, it, None)
                if chunk is None:
                    break
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    parts.append(delta)
                    yield delta
        else:
            resp = await asyncio.to_thread(self.client.chat.completions.create, **kwargs)
            content = resp.choices[0].message.content or ""
            parts.append(content)
            yield content
        full = "".join(parts).strip()
        if full:
            self._remember(text, full)
