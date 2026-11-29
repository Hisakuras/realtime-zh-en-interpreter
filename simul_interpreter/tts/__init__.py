from .edge import EdgeTTS  # noqa: F401
from .openai_tts import OpenAITTS  # noqa: F401
from .sapi import SAPITTS  # noqa: F401
try:
    from .qwen3 import Qwen3TTS  # noqa: F401
except Exception:
    pass
try:
    from .kokoro import KokoroTTS  # noqa: F401
except Exception:
    pass
from .base import TTSProvider  # noqa: F401
