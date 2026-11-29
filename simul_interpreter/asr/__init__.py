from .whisper import FasterWhisperASR  # noqa: F401
try:
    from .qwen3 import Qwen3ASR  # noqa: F401
except Exception:
    pass
from .base import ASRProvider  # noqa: F401
