# Simul-Interpreter — Real-time Chinese→English Interpretation for OBS

> Local speech recognition + LLM translation + English speech synthesis, delivering **live bilingual captions** for OBS streams.
> This is a plugin-based rewrite of [`Hisakuras/realtime-zh-en-interpreter`](https://github.com/Hisakuras/realtime-zh-en-interpreter). The original single-file script is kept as `simul_interpreter_openai.py` for reference.

[中文文档](README.md) | English

---

## 1. Features

| Feature | Description |
|---|---|
| Real-time interpreting | Streaming microphone input → Chinese ASR → English translation → English speech, ~1–2 s end-to-end |
| Bilingual captions | Partial captions refresh while speaking; final results are pushed to OBS via SSE |
| Endpoint detection | WebRTC VAD replaces fixed-duration slicing, so sentences are cut at natural pauses |
| GPU or CPU | faster-whisper + ctranslate2; Turing cards must use `int8`, with automatic CPU/int8 fallback when CUDA runtime is missing |
| Pluggable | `asr` / `translator` / `tts` / `output` providers, extensible via `@register` or entry points |
| Layered config | CLI > environment variables > `.env` > `configs/<profile>.yaml` > code defaults |
| Translation quality | Rolling context, hit-only glossary, translation memory (skips LLM for repeated text) |
| Hallucination guard | Disables Whisper context carry-over, adds a VAD energy gate and stricter silence rules |
| Multiple outputs | OBS SSE overlay, local caption window, subtitle JSONL, speech WAV |

---

## 2. Pipeline

```
  Microphone / WAV (16 kHz mono)
          │  sounddevice RawInputStream (auto resample/downmix for non-16k devices)
          ▼
  WebRTC VAD + energy gate ──► Segment(partial) ──► live caption refresh
          │ silence endpoint → Segment(final)
          ▼
  faster-whisper (local ASR)
          ▼
  OpenAI-compatible LLM (DeepSeek, etc.) ──► glossary / memory / context
          ▼
  TTS (SAPI / edge / OpenAI-compatible) ──► speech WAV + local playback
          ▼
  EventBus ──► /stream (SSE) ──► OBS browser source
            ├──► subtitles.jsonl
            └──► speech.wav
```

The core is `simul_interpreter/pipeline.py`: audio capture, segmentation, translation and speech synthesis run as four concurrent asyncio tasks. A `_pending` counter guarantees that final translations and TTS finish before shutdown.

---

## 3. Repository layout

```
.
├── run.py                       # CLI entry point (or `simul-interpreter` after pip install -e .)
├── run.cmd                      # Windows double-click launcher
├── simul_interpreter_openai.py  # Original single-file script, kept for reference
├── configs/
│   ├── default.yaml             # Defaults
│   ├── local.yaml               # GPU + DeepSeek + Windows SAPI
│   ├── lowcost.yaml             # CPU + no TTS
│   └── cloud.yaml               # OpenAI-compatible gateway
├── simul_interpreter/
│   ├── cli.py                   # CLI args, --doctor, --list-plugins
│   ├── config.py                # Layered configuration loader
│   ├── events.py                # Event bus (queue and callback subscriptions)
│   ├── pipeline.py              # Main pipeline
│   ├── vad.py                   # WebRTC VAD segmentation + energy gate
│   ├── registry.py              # Provider registry / plugin loader
│   ├── asr/                     # whisper.py (CUDA DLL setup + CPU fallback)
│   ├── translator/              # openai_compat.py (streaming + glossary + memory)
│   ├── tts/                     # sapi.py / edge.py / openai_tts.py
│   └── output/                  # obs.py (SSE) / recorder.py / window.py
├── plugins/                     # Third-party plugins (*.py), auto-loaded
├── tests/                       # pytest suite
├── README-SETUP.md              # Local setup and verification notes (Chinese)
└── verify_http.py               # HTTP/SSE self-check
```

---

## 4. Requirements

- **Python ≥ 3.10**, 3.11 recommended (tested with 3.11.15)
- **Windows 10/11** for SAPI TTS and audio-device loopback; Linux/macOS can use edge/openai TTS
- **Optional GPU**: NVIDIA with CUDA 12 runtime libraries. Turing cards (GTX 16xx) require `int8`; `float16` / `int8_float16` are rejected by ctranslate2.
- **ffmpeg**: required by all TTS providers (SAPI emits WAV, ffmpeg converts it to 16 kHz PCM; edge/openai also use it for transcoding)
- **OBS optional**: captions can be viewed in a browser or via scripts without installing OBS

The default model is `Systran/faster-whisper-small`, downloaded from Hugging Face on first run. In China, set `HF_ENDPOINT=https://hf-mirror.com`.

---

## 5. Installation

```bash
# 1. Create an isolated virtual environment (uv example)
uv venv --python <path-to-python3.11> .venv

# 2. Install dependencies
PYTHONPATH= uv pip install --python .venv/Scripts/python.exe -r requirements.txt

# 3. Configure your API key
cp .env.example .env
# edit .env and set SI_TRANSLATOR__API_KEY

# 4. Check the environment
PYTHONPATH= .venv/Scripts/python.exe run.py --doctor
```

> Inside Hermes Agent's terminal, the injected `PYTHONPATH` breaks the venv. Prefix every command with `PYTHONPATH=`. A normal shell does not need this.

### CUDA runtime libraries (Windows)

The `ctranslate2` wheel does not bundle CUDA runtime libraries. GPU mode needs the `nvidia-cublas-cu12` and `nvidia-cudnn-cu12` wheels installed into the venv; the code automatically registers their `bin/` folders as DLL search paths. **Keep the full wheel filenames — uv refuses wheels named `cublas.whl` / `cudnn.whl`:**

```
nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl
nvidia_cudnn_cu12-9.28.1.4-py3-none-win_amd64.whl
```

```bash
PYTHONPATH= uv pip install --python .venv/Scripts/python.exe \
  .wheels/named/nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl \
  .wheels/named/nvidia_cudnn_cu12-9.28.1.4-py3-none-win_amd64.whl
```

If the runtime is missing, the program prints a fallback notice and keeps running on CPU/int8 instead of crashing. `fetch_and_test_gpu.sh` automates download, verification, installation and a GPU smoke test; with a slow network you can download the wheels manually and put them in `.wheels/named/`.

---

## 6. Configuration

### Precedence

```
CLI args  >  environment (SI_*)  >  .env  >  configs/<profile>.yaml  >  defaults
```

Environment variables use the `SI_` prefix and `__` for nesting, e.g.:

```bash
export SI_ASR__DEVICE=cpu
export SI_ASR__COMPUTE_TYPE=int8
export SI_TRANSLATOR__MODEL=deepseek-chat
export SI_VAD__ENERGY_THRESHOLD=120     # lower it if the mic is quiet and words are dropped
export SI_OUTPUT__PORT=5000
```

### Profiles

| Profile | Use case |
|---|---|
| `default` | Defaults, GPU first with CPU fallback |
| `local` | Recommended local setup: GPU int8 + DeepSeek + Windows SAPI |
| `lowcost` | CPU int8, TTS disabled, cheaper |
| `cloud` | OpenAI-compatible gateway for translation/TTS |

### Common settings

| Group | Key | Default | Description |
|---|---|---|---|
| global | `mode` | `mic` | `mic` live microphone / `file` file input |
| global | `output_dir` | `out` | Subtitle and speech output directory |
| `asr` | `model` | `small` | faster-whisper model name or local path |
| `asr` | `device` | `cuda` | `cuda` / `cpu` |
| `asr` | `compute_type` | `float16` | Use `int8` on Turing cards |
| `asr` | `language` | `zh` | Source language |
| `asr` | `condition_on_previous_text` | `false` | Prevents hallucination loops |
| `asr` | `no_speech_threshold` | `0.6` | Probability above which audio is treated as silence |
| `vad` | `aggressiveness` | `3` | WebRTC VAD aggressiveness; higher is stricter |
| `vad` | `min_speech_ms` | `400` | Shorter bursts are not sent to ASR |
| `vad` | `min_silence_ms` | `350` | Silence duration that ends a segment |
| `vad` | `max_speech_ms` | `8000` | Force a cut after this duration |
| `vad` | `energy_threshold` | `200` | int16 RMS gate for background noise |
| `translator` | `base_url` | DeepSeek | Any OpenAI-compatible endpoint |
| `translator` | `model` | `deepseek-chat` | Model name |
| `translator` | `stream` | `true` | Streaming output |
| `translator` | `glossary_file` | empty | One `Chinese=English` term per line |
| `translator` | `memory_file` | empty | Translation-memory JSONL |
| `translator` | `context_turns` | `3` | Rolling context turns |
| `tts` | `provider` | `sapi` | `sapi` / `edge` / `openai` / `none` |
| `tts` | `voice` | `Microsoft Zira Desktop` | English female voice |
| `output` | `sse` | `true` | Start the OBS HTTP server |
| `output` | `window` | `false` | Open a local caption window |
| `output` | `recorder` | `true` | Write JSONL/WAV |
| `output` | `port` | `5000` | HTTP port |
| `audio` | `rate` / `channels` | `16000` / `1` | Internal format; other device formats are resampled automatically |

---

## 7. Usage

### CLI arguments

| Argument | Description |
|---|---|
| `--profile` | `default` / `local` / `lowcost` / `cloud` |
| `--mode` | `mic` or `file` |
| `--input` | 16 kHz mono WAV for file mode |
| `--output-dir` | Output directory |
| `--asr-device` | Override ASR device: `cuda` / `cpu` |
| `--tts` | Override TTS: `sapi` / `edge` / `openai` / `none` |
| `--no-sse` | Do not start the HTTP/SSE server |
| `--doctor` | Environment self-check (GPU, input devices, ffmpeg, config) |
| `--list-plugins` | List registered providers |

### Live microphone interpreting

```bash
PYTHONPATH= .venv/Scripts/python.exe run.py --profile local --mode mic
```

Speak Chinese into the microphone. The terminal prints pipeline status and the OBS browser source shows bilingual captions in real time.

### File mode (no microphone needed)

```bash
PYTHONPATH= .venv/Scripts/python.exe run.py \
  --profile local --mode file --input test_zh.wav --output-dir out_test
```

Input must be a **16 kHz mono WAV**. Convert other formats with ffmpeg:

```bash
ffmpeg -i input.mp3 -ar 16000 -ac 1 -c:a pcm_s16le test_zh.wav
```

### OBS setup

1. OBS → Sources → **Browser**
2. URL: `http://localhost:5000/overlay`
3. Suggested size: 1920×180 (transparent background, captions centered at the bottom)
4. Start the interpreter; captions appear as you speak

You can also open the URL in a regular browser. OBS is not required for recognition or translation.

---

## 8. HTTP / SSE API

| Path | Description |
|---|---|
| `GET /health` | Health check, returns `ok` |
| `GET /overlay` | Transparent caption page for OBS, with `EventSource('/stream')` built in |
| `GET /stream` | SSE caption stream; sends `: ping` every 10 s when idle |

Each event is one `data: <json>` line:

```json
{"zh": "欢迎大家来体验语音识别模型", "en": "", "final": true}
{"zh": "", "en": "Welcome everyone to experience the speech recognition model.", "final": true}
```

`final=false` is a partial caption (caption refresh only); `final=true` is a finished translation (written to JSONL and spoken by TTS).

Self-check:

```bash
PYTHONPATH= .venv/Scripts/python.exe verify_http.py
```

---

## 9. Output files

Written incrementally into `--output-dir`:

- **`subtitles.jsonl`** — one line per final segment: `{"seg_id": 0, "zh": "...", "en": "..."}`
- **`speech.wav`** — 16 kHz, mono, 16-bit English speech synthesized by TTS

---

## 10. Translation quality and cost

1. **Rolling context** — the last `context_turns` Chinese/English pairs act as few-shot examples for consistency.
2. **Glossary** — each line of `glossary_file` is `Chinese=English`; only terms present in the current text are injected into the system prompt.
3. **Translation memory** — a JSONL file; repeated source text returns the cached translation without calling the LLM.
4. **Hallucination guard** — fixed nonsense captions during silence (e.g. «字幕by索兰娅») are suppressed by:
   - `asr.condition_on_previous_text=false` to cut Whisper's carry-over dependency
   - `vad.aggressiveness=3` and `min_speech_ms=400` for stricter speech detection
   - `vad.energy_threshold=200` to drop low-RMS frames
   - Whisper's `no_speech_threshold`, `log_prob_threshold` and `compression_ratio_threshold`

> If a low-gain microphone causes normal speech to be filtered out, lower `SI_VAD__ENERGY_THRESHOLD` (e.g. 80–120).

---

## 11. Plugins

Provider interfaces:

```python
# asr
class MyASR:
    async def transcribe(self, pcm: bytes) -> str: ...   # 16 kHz int16 PCM → Chinese text

# translator
class MyTranslator:
    async def translate(self, text: str, context):       # Chinese → streaming English
        ...
        yield "Hello"

# tts
class MyTTS:
    async def synthesize(self, text: str) -> bytes: ...  # English → 16 kHz int16 PCM
```

Register a provider:

```python
from simul_interpreter.registry import register

@register("tts", "my_tts")
class MyTTS:
    async def synthesize(self, text): ...
```

Drop the file into `plugins/` to auto-load it, or package it as an entry point in the `simul_interpreter.plugins` group. Inspect the registry with `--list-plugins`:

```
asr: faster_whisper
translator: openai_compat
tts: edge, openai, sapi, silent
```

See `plugins/example_tts.py` for a silent TTS example. The registry has an `output` category, but the built-in outputs (SSE, recorder, window) are currently assembled directly in `Pipeline.setup()` and do not yet go through the registry.

---

## 12. Tests and verified results

```bash
PYTHONPATH= .venv/Scripts/python.exe -m pytest -q tests
PYTHONPATH= .venv/Scripts/python.exe -m compileall -q simul_interpreter run.py tests
PYTHONPATH= .venv/Scripts/python.exe verify_http.py
```

| Item | Result |
|---|---|
| Unit tests | **9 passed** |
| GPU / int8 end-to-end | Passed; a 5.5 s sample transcribed in **0.69 s** (~8× real time), no CPU fallback |
| File mode | Chinese ASR → DeepSeek translation → SAPI speech → JSONL/WAV passed |
| Microphone mode | 35.9 s live recording, 9 segments recognized and translated |
| SSE / OBS | `/health`, `/overlay`, `/stream` OK; both Chinese and English caption events pushed successfully |
| Silence hallucination | 6 s low-noise silence → subtitle file is 0 bytes, no phantom captions |

---

## 13. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Library cublas64_12.dll is not found` | Install the CUDA 12 cuBLAS/cuDNN wheels, or accept the automatic CPU/int8 fallback |
| `wheel filename invalid: Must have a version` | Do not rename wheels; keep the full versioned filenames |
| edge-tts only emits `SentenceBoundary`, no audio | Network/service issue; the default is Windows offline SAPI |
| `Invalid device [PaErrorCode -9996]` | Device does not support 16 kHz mono; the code already opens at the device's native rate and resamples. Otherwise set `SI_AUDIO__DEVICE` explicitly |
| Phantom captions during silence | See the hallucination guard above; tune `vad.energy_threshold` |
| Normal speech filtered out, words missing | Lower `SI_VAD__ENERGY_THRESHOLD` or set `SI_VAD__AGGRESSIVENESS=2` |
| Port 5000 already in use | `SI_OUTPUT__PORT=5001` and update the OBS URL |
| numpy ABI errors in Hermes terminal | Prefix every command with `PYTHONPATH=` |

---

## 14. Known limitations

- This is a **cascade** pipeline (ASR → translation → TTS), not an end-to-end speech-to-speech model; latency is about 1–2 s. The `engine: realtime` setting is reserved but not implemented.
- The prompt is fixed for **Chinese → English**; other languages require changing `translator.system_prompt` and `asr.language`.
- No speaker diarization: overlapping speakers are mixed into one stream.
- Windows SAPI voices sound robotic; use edge/openai TTS for more natural speech.
- Translation memory matches exact source text; lightly reworded sentences do not hit the cache.

---

## 15. Development

- Add a provider: implement the interface in the matching subpackage, register it with `@register`, and add a pytest case.
- After changes, run `pytest -q tests`, `compileall`, and `run.py --doctor`.
- Use `feat:` / `fix:` / `docs:` prefixes in commit messages, e.g. `fix(asr): suppress silence hallucinations`.
- Local setup notes and the full debugging history are in `README-SETUP.md` (Chinese).

---

## 16. License

MIT License, inherited from the original repository (`LICENSE`).
