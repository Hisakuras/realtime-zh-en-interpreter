"""插件示例：空 TTS（只写字幕，不发声）。复制到 plugins/ 即自动注册。"""
from simul_interpreter.registry import register as provider

@provider("tts", "silent")
class SilentTTS:
    def __init__(self, cfg):
        self.cfg = cfg
    async def synthesize(self, text: str) -> bytes:
        return b""
