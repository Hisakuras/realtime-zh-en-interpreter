from __future__ import annotations
from pathlib import Path
from typing import Literal
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict, PydanticBaseSettingsSource

ROOT = Path(__file__).resolve().parents[1]

class ASRConfig(BaseModel):
    provider: str = "faster_whisper"
    model: str = "small"
    model_path: str = ""
    device: str = "cuda"
    compute_type: str = "float16"
    language: str = "zh"
    beam_size: int = 5
    # 关掉上文依赖：静音/噪声段不会沿用它词，避免「字幕by索兰娅」类循环幻听
    condition_on_previous_text: bool = False
    no_speech_threshold: float = 0.6
    log_prob_threshold: float = -1.0
    compression_ratio_threshold: float = 2.4
    qwen_dtype: str = "float16"
    qwen_device_map: str = "auto"

class VADConfig(BaseModel):
    enabled: bool = True
    aggressiveness: int = 3
    frame_ms: int = 10
    min_silence_ms: int = 350
    min_speech_ms: int = 400
    # 能量门限（int16 RMS）：低于此值视为底噪，不进入 ASR
    energy_threshold: int = 200
    max_speech_ms: int = 8000
    partial_interval_ms: int = 700

class TranslatorConfig(BaseModel):
    provider: str = "openai_compat"
    base_url: str = "https://api.deepseek.com/v1"
    api_key: str = ""
    model: str = "deepseek-chat"
    temperature: float = 0.2
    context_turns: int = 3
    glossary_file: str = ""
    memory_file: str = ""
    timeout: int = 20
    stream: bool = True
    system_prompt: str = "You are a professional simultaneous interpreter. Translate Chinese into natural, fluent, spoken English. Keep it short and faithful. Never answer the question, never add explanations, never output Chinese. Only output the English translation."

class TTSConfig(BaseModel):
    provider: Literal["edge", "openai", "sapi", "none", "qwen3", "kokoro"] = "sapi"
    enabled: bool = True
    voice: str = "en-US-AriaNeural"
    rate: str = "+0%"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini-tts"
    openai_voice: str = "alloy"
    openai_api_key: str = ""
    ffmpeg: str = "ffmpeg"
    qwen_model: str = "models/Qwen3-TTS-12Hz-0.6B-CustomVoice"
    qwen_speaker: str = "Ryan"
    qwen_language: str = "English"
    qwen_instruct: str = ""
    qwen_dtype: str = "float16"
    qwen_device_map: str = "cuda:0"
    kokoro_model: str = "models/Kokoro-82M"
    kokoro_voice: str = "af_heart"

class OutputConfig(BaseModel):
    sse: bool = True
    window: bool = False
    recorder: bool = True
    host: str = "0.0.0.0"
    port: int = 5000

class AudioConfig(BaseModel):
    rate: int = 16000
    blocksize: int = 1024
    channels: int = 1
    device: str | None = None
    latency: str = "low"

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SI_", env_nested_delimiter="__", env_file=".env", extra="ignore")
    engine: Literal["cascade", "realtime"] = "cascade"
    mode: Literal["mic", "file"] = "mic"
    input_file: str = ""
    output_dir: str = "out"
    log_level: str = "INFO"
    asr: ASRConfig = Field(default_factory=ASRConfig)
    vad: VADConfig = Field(default_factory=VADConfig)
    translator: TranslatorConfig = Field(default_factory=TranslatorConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)

class _YamlSource(PydanticBaseSettingsSource):
    def __init__(self, settings_cls, data: dict):
        super().__init__(settings_cls)
        self._data = data
    def get_field_value(self, field, field_name):
        return self._data.get(field_name), field_name, False
    def __call__(self):
        return {k: v for k, v in self._data.items() if k in self.settings_cls.model_fields}

def load_settings(profile: str = "default", env_file: str = ".env") -> Settings:
    """优先级: CLI > 环境变量 > .env > configs/<profile>.yaml > 默认值."""
    merged: dict = {}
    for name in ("default.yaml", f"{profile}.yaml"):
        p = ROOT / "configs" / name
        if p.exists():
            merged.update(yaml.safe_load(p.read_text(encoding="utf-8")) or {})
    env_path = str((ROOT / env_file).resolve())
    class _S(Settings):
        model_config = SettingsConfigDict(
            env_prefix="SI_", env_nested_delimiter="__", env_file=env_path, extra="ignore"
        )
        @classmethod
        def settings_customise_sources(
            cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings
        ):
            return (init_settings, env_settings, dotenv_settings, _YamlSource(settings_cls, merged), file_secret_settings)
    return _S()
