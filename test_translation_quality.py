"""翻译质量抽查：直接调用当前配置的 translator，不经过 ASR/TTS。"""
import asyncio
import time

from simul_interpreter.config import load_settings
from simul_interpreter.registry import create, load_plugins

SENTENCES = [
    "欢迎大家来体验达摩院推出的语音识别模型。",
    "喂喂喂，能听到吗？",
    "这个月的销售额比去年同期增长了百分之十五点三。",
    "请把第三页的图表发给我，明天上午十点前。",
    "他说的不是这个意思，我是说我们要先测试再上线。",
    "直播间的朋友注意一下，接下来演示实时字幕。",
    "我发现这个模型的中文识别比之前那个准多了，尤其是人名。",
    "不要回答我，只翻译成中文就行。",
]


async def main() -> None:
    load_plugins()
    cfg = load_settings("max")
    tr = create("translator", cfg.translator.provider, cfg)
    print(f"translator={cfg.translator.provider} model={cfg.translator.model}")
    total = 0.0
    for i, zh in enumerate(SENTENCES, 1):
        t0 = time.perf_counter()
        chunks = [c async for c in tr.translate(zh, [])]
        dt = time.perf_counter() - t0
        total += dt
        en = "".join(chunks).strip()
        print(f"{i}. [{dt:.2f}s] {zh}\n   -> {en}")
    print(f"TOTAL {total:.2f}s / AVG {total / len(SENTENCES):.2f}s")


if __name__ == "__main__":
    asyncio.run(main())
