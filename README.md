# Simul-Interpreter — 实时中译英直播同传

中文 | [English](README-EN.md)

> 本地语音识别 + LLM 翻译 + 英文语音合成，给 OBS 直播提供**实时双语字幕**。
> 本项目是 [`Hisakuras/realtime-zh-en-interpreter`](https://github.com/Hisakuras/realtime-zh-en-interpreter) 的插件化重构版；原版单文件 `simul_interpreter_openai.py` 保留在仓库根目录以便对照。

---

## 1. 它能做什么

| 能力 | 说明 |
|---|---|
| 实时同传 | 麦克风流式输入，中文识别 → 英文翻译 → 英文语音，端到端约 1–2 秒 |
| 双语字幕 | partial 字幕实时刷新；final 结果经 SSE 推送到 OBS 浏览器源 |
| 端点切句 | WebRTC VAD 替代固定时长切片，按语义停顿断句，避免把一句话切成碎片 |
| GPU / CPU | faster-whisper + ctranslate2；Turing 等老卡用 `int8`，缺 CUDA 运行库自动回退 CPU/int8 |
| 插件化 | `asr` / `translator` / `tts` / `output` 四类 provider，可通过 `@register` 或 entry point 扩展 |
| 配置分层 | CLI > 环境变量 > `.env` > `configs/<profile>.yaml` > 代码默认值 |
| 翻译增强 | 滚动上下文、命中式术语表、翻译记忆（相同原文跳过 LLM 调用） |
| 幻听治理 | 关闭 Whisper 上文依赖 + VAD 能量门限 + 更严格的静音判定，抑制静音段乱码字幕 |
| 多输出 | OBS SSE 字幕页、本机字幕窗口、字幕 JSONL、英文语音 WAV |

---

## 2. 处理链路

```
  麦克风 / WAV(16kHz mono)
          │  sounddevice RawInputStream（非 16k 设备自动重采样+降混）
          ▼
   WebRTC VAD + 能量门限  ──►  Segment(partial) ──► 字幕实时刷新
          │ 静音端点 → Segment(final)
          ▼
   faster-whisper（本地 ASR）
          ▼
   OpenAI 兼容 LLM（DeepSeek 等）──► 术语表 / 翻译记忆 / 上下文
          ▼
   TTS（SAPI / edge / OpenAI 兼容）──► 英文语音 WAV + 本地播放
          ▼
   EventBus ──► /stream(SSE) ──► OBS 浏览器源
            ├──► subtitles.jsonl
            └──► speech.wav
```

核心实现在 `simul_interpreter/pipeline.py`：音频、切句、翻译、播报四个任务并发运行，用 `_pending` 计数保证 final 翻译和 TTS 结束后才退出。

---

## 3. 目录结构

```
.
├── run.py                       # CLI 入口（也可 pip install -e . 后用 simul-interpreter）
├── run.cmd                      # Windows 双击启动脚本
├── simul_interpreter_openai.py  # 原版单文件，保留作参考
├── configs/
│   ├── default.yaml             # 默认值
│   ├── local.yaml               # GPU + DeepSeek + Windows SAPI
│   ├── lowcost.yaml             # CPU + 关闭 TTS
│   └── cloud.yaml               # OpenAI 兼容网关
├── simul_interpreter/
│   ├── cli.py                   # 命令行参数、--doctor、--list-plugins
│   ├── config.py                # 分层配置加载
│   ├── events.py                # 事件总线（队列 + 回调两种订阅方式）
│   ├── pipeline.py              # 主流水线
│   ├── vad.py                   # WebRTC VAD 切句 + 能量门限
│   ├── registry.py              # provider 注册表 / 插件加载
│   ├── asr/                     # whisper.py（CUDA DLL 注册 + CPU 回退）
│   ├── translator/              # openai_compat.py（流式翻译 + 术语表 + 记忆）
│   ├── tts/                     # sapi.py / edge.py / openai_tts.py
│   └── output/                  # obs.py(SSE) / recorder.py / window.py
├── plugins/                     # 放第三方插件 *.py，自动加载
├── tests/                       # pytest 测试
├── README-SETUP.md              # 本机安装与验证记录（含排错历史）
└── verify_http.py               # HTTP/SSE 自检脚本
```

---

## 4. 环境要求

- **Python ≥ 3.10**，推荐 3.11（本机实测 3.11.15）
- **Windows 10/11**（SAPI TTS、声卡回环相关）；Linux/macOS 可用 edge/openai TTS
- **GPU 可选**：NVIDIA + CUDA 12 运行库。Turing（GTX 16xx）须用 `int8`，不能用 `float16` / `int8_float16`
- **ffmpeg**：所有 TTS 都需要（SAPI 生成 WAV 后用 ffmpeg 转成 16kHz PCM；edge/openai 也依赖它转码）
- **OBS 可选**：不装也能通过浏览器或脚本查看字幕

模型默认 `Systran/faster-whisper-small`，首次运行从 Hugging Face 下载（国内可设 `HF_ENDPOINT=https://hf-mirror.com`）。

---

## 5. 安装

```bash
# 1. 建独立虚拟环境（示例用 uv）
uv venv --python <python3.11路径> .venv

# 2. 安装依赖
PYTHONPATH= uv pip install --python .venv/Scripts/python.exe -r requirements.txt

# 3. 配置密钥
cp .env.example .env
# 编辑 .env，填入 SI_TRANSLATOR__API_KEY 等

# 4. 自检
PYTHONPATH= .venv/Scripts/python.exe run.py --doctor
```

> 在 Hermes Agent 的终端里，注入的 `PYTHONPATH` 会污染 venv，所有命令都要加 `PYTHONPATH=`。普通终端不需要。

### GPU 运行库（Windows）

`ctranslate2` 的 wheel 不含 CUDA 运行库。GPU 模式需要把 `nvidia-cublas-cu12` 和 `nvidia-cudnn-cu12` 的 wheel 安装到 venv，代码会自动把包内 `bin/` 注册为 DLL 搜索路径。**wheel 文件名必须带版本**，不能改成 `cublas.whl` / `cudnn.whl`，否则 uv 会拒绝安装：

```
nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl
nvidia_cudnn_cu12-9.28.1.4-py3-none-win_amd64.whl
```

```bash
PYTHONPATH= uv pip install --python .venv/Scripts/python.exe \
  .wheels/named/nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl \
  .wheels/named/nvidia_cudnn_cu12-9.28.1.4-py3-none-win_amd64.whl
```

缺运行库时程序会打印回退提示并继续用 CPU/int8，不会崩。`fetch_and_test_gpu.sh` 是自动下载/校验/安装/测试脚本；断网慢时可手动下载 wheel 后放到 `.wheels/named/`。

---

## 6. 配置

### 优先级

```
CLI 参数  >  环境变量(SI_*)  >  .env  >  configs/<profile>.yaml  >  代码默认值
```

环境变量用 `SI_` 前缀 + `__` 表示嵌套，例如：

```bash
export SI_ASR__DEVICE=cpu
export SI_ASR__COMPUTE_TYPE=int8
export SI_TRANSLATOR__MODEL=deepseek-chat
export SI_VAD__ENERGY_THRESHOLD=120     # 麦克风很安静、漏字时调低
export SI_OUTPUT__PORT=5000
```

### 配置档

| profile | 用途 |
|---|---|
| `default` | 默认配置，GPU 优先，缺库回退 CPU |
| `local` | 本机推荐：GPU int8 + DeepSeek + Windows SAPI |
| `lowcost` | CPU int8、关闭 TTS，适合无显卡/节省 API |
| `cloud` | OpenAI 兼容网关的翻译/TTS |
| `max` | 0.6B 高质量档：Qwen3-ASR-0.6B + Kokoro-82M，需 `.venv-max` |

### 0.6B 高质量档（max）

本机 GTX 1660 SUPER 6GB 上的实用上限：`Qwen3-ASR-0.6B`（float16/cuda:0）+ DeepSeek 翻译 + `Kokoro-82M`（`af_heart`）英文 TTS。模型权重放在 `models/`（已 gitignore），运行在独立的 `.venv-max`，不影响稳定档 `.venv`。

```bash
PYTHONPATH= .venv-max/Scripts/python.exe run.py --profile max   --mode file --input test_zh.wav --output-dir out_max06 --no-sse
```

实测：5.5s 样例 ASR RTF≈0.39、Kokoro TTS RTF≈1.0，整体接近实时；冷启动约 38s（主要是 ASR 加载）。`Qwen3-TTS-0.6B` 可作备选但本机 float16 会触发 CUDA assert，需 `float32 + do_sample=False`，RTF≈3.9，不适合实时。`test_max_limit.py` 与 `test_translation_quality.py` 分别用于模型上限和翻译质量抽查。

### 常用配置项

| 分组 | 键 | 默认值 | 说明 |
|---|---|---|---|
| 全局 | `mode` | `mic` | `mic` 实时麦克风 / `file` 文件输入 |
| 全局 | `output_dir` | `out` | 字幕与语音输出目录 |
| `asr` | `model` | `small` | faster-whisper 模型名或本地路径 |
| `asr` | `device` | `cuda` | `cuda` / `cpu` |
| `asr` | `compute_type` | `float16` | Turing 卡请设 `int8` |
| `asr` | `language` | `zh` | 源语言 |
| `asr` | `condition_on_previous_text` | `false` | 关闭上文依赖，防止幻听循环 |
| `asr` | `no_speech_threshold` | `0.6` | 高于此概率判为无语音 |
| `vad` | `aggressiveness` | `3` | WebRTC VAD 激进度，越大越严格 |
| `vad` | `min_speech_ms` | `400` | 短于此时长不送 ASR |
| `vad` | `min_silence_ms` | `350` | 静音多久断句 |
| `vad` | `max_speech_ms` | `8000` | 最长强制断句 |
| `vad` | `energy_threshold` | `200` | int16 RMS 门限，滤底噪 |
| `translator` | `base_url` | DeepSeek | 任意 OpenAI 兼容端点 |
| `translator` | `model` | `deepseek-chat` | 模型名 |
| `translator` | `stream` | `true` | 流式输出 |
| `translator` | `glossary_file` | 空 | 术语表文件，每行 `中文=English` |
| `translator` | `memory_file` | 空 | 翻译记忆 JSONL |
| `translator` | `context_turns` | `3` | 滚动上下文轮数 |
| `tts` | `provider` | `sapi` | `sapi` / `edge` / `openai` / `none` |
| `tts` | `voice` | `Microsoft Zira Desktop` | 英文女声 |
| `output` | `sse` | `true` | 启动 OBS HTTP 服务 |
| `output` | `window` | `false` | 打开本机字幕窗口 |
| `output` | `recorder` | `true` | 写 JSONL/WAV |
| `output` | `port` | `5000` | HTTP 端口 |
| `audio` | `rate` / `channels` | `16000` / `1` | 管线内部采样格式；设备不同会自动重采样 |

---

## 7. 运行

### 命令行参数

| 参数 | 说明 |
|---|---|
| `--profile` | 配置档：`default` / `local` / `lowcost` / `cloud` |
| `--mode` | `mic` 或 `file` |
| `--input` | file 模式的 16kHz 单声道 WAV |
| `--output-dir` | 输出目录 |
| `--asr-device` | 覆盖 ASR 设备：`cuda` / `cpu` |
| `--tts` | 覆盖 TTS：`sapi` / `edge` / `openai` / `kokoro` / `qwen3` / `none` |
| `--no-sse` | 不启动 HTTP/SSE 服务 |
| `--doctor` | 环境自检（GPU、输入设备、ffmpeg、配置） |
| `--list-plugins` | 列出已注册 provider |

### 实时麦克风同传

```bash
PYTHONPATH= .venv/Scripts/python.exe run.py --profile local --mode mic
```

对着麦克风说中文，终端会打印流水线状态；OBS 浏览器源会同步显示中英双语字幕。

### 文件模式（无麦克风也能测）

```bash
PYTHONPATH= .venv/Scripts/python.exe run.py \
  --profile local --mode file --input test_zh.wav --output-dir out_test
```

输入必须是 **16kHz 单声道 WAV**，不是的话先用 ffmpeg 转：

```bash
ffmpeg -i input.mp3 -ar 16000 -ac 1 -c:a pcm_s16le test_zh.wav
```

### OBS 接入

1. OBS → 来源 → **浏览器**
2. URL 填 `http://localhost:5000/overlay`
3. 宽高建议 1920×180（透明背景，字幕在底部居中）
4. 启动同传进程后即可看到字幕

也可以直接用浏览器打开该地址验证；不装 OBS 不影响识别与翻译。

---

## 8. HTTP / SSE 接口

| 路径 | 说明 |
|---|---|
| `GET /health` | 健康检查，返回 `ok` |
| `GET /overlay` | OBS 用的透明字幕页，内置 `EventSource('/stream')` |
| `GET /stream` | SSE 字幕流，10 秒无事件发心跳 `: ping` |

事件格式（每行一条 `data: <json>`）：

```json
{"zh": "欢迎大家来体验语音识别模型", "en": "", "final": true}
{"zh": "", "en": "Welcome everyone to experience the speech recognition model.", "final": true}
```

`final=false` 是说话过程中的 partial（只更新字幕），`final=true` 才是已完成的翻译句子（会写 JSONL、触发 TTS）。

自检：

```bash
PYTHONPATH= .venv/Scripts/python.exe verify_http.py
```

---

## 9. 输出文件

运行结束后（或运行中增量写入）在 `--output-dir` 下生成：

- **`subtitles.jsonl`**：每行 `{"seg_id": 0, "zh": "...", "en": "..."}`，便于后期校对或做字幕文件
- **`speech.wav`**：16000 Hz / 单声道 / 16-bit 的英文合成语音

---

## 10. 翻译质量与成本

1. **滚动上下文**：最近 `context_turns` 轮中英句对作为 few-shot，保持术语与语气一致。
2. **术语表**：`glossary_file` 每行 `中文=English`，只把**当前文本命中**的术语注入 system prompt，不浪费 token。
3. **翻译记忆**：`memory_file` 为 JSONL；相同原文再次出现时直接返回缓存译文，跳过 LLM 调用，稳定且省钱。
4. **幻听治理**（静音段出现固定乱码字幕，如「字幕by索兰娅」）：
   - `asr.condition_on_previous_text=false`：切断 Whisper 对上一句的依赖
   - `vad.aggressiveness=3`、`min_speech_ms=400`：更严格地判定语音段
   - `vad.energy_threshold=200`：低于该 RMS 的帧直接丢弃
   - Whisper 的 `no_speech_threshold` / `log_prob_threshold` / `compression_ratio_threshold` 联合过滤

> 若麦克风增益很低导致正常语句被过滤，调低 `SI_VAD__ENERGY_THRESHOLD`（如 80–120）。

---

## 11. 插件开发

四类接口：

```python
# asr
class MyASR:
    async def transcribe(self, pcm: bytes) -> str: ...      # 16kHz int16 PCM → 中文

# translator
class MyTranslator:
    async def translate(self, text: str, context):          # 中文 → 流式 yield 英文
        ...
        yield "Hello"

# tts
class MyTTS:
    async def synthesize(self, text: str) -> bytes: ...     # 英文 → 16kHz int16 PCM
```

注册方式：

```python
from simul_interpreter.registry import register

@register("tts", "my_tts")
class MyTTS:
    async def synthesize(self, text): ...
```

把文件放进 `plugins/` 即自动加载；或打包为 entry point 组 `simul_interpreter.plugins`。用 `--list-plugins` 查看当前注册表：

```
asr: faster_whisper
translator: openai_compat
tts: edge, openai, sapi, silent
```

示例见 `plugins/example_tts.py`（静音 TTS）。注册表包含 `output` 分类，但当前输出器（SSE / 录制 / 窗口）在 `Pipeline.setup()` 中按配置直接装配，尚未走注册表。

---

## 12. 测试与已验证结果

```bash
PYTHONPATH= .venv/Scripts/python.exe -m pytest -q tests        # 单元测试
PYTHONPATH= .venv/Scripts/python.exe -m compileall -q simul_interpreter run.py tests
PYTHONPATH= .venv/Scripts/python.exe verify_http.py            # HTTP/SSE 自检
```

当前状态：

| 项目 | 结果 |
|---|---|
| 单元测试 | **9 passed** |
| GPU / int8 端到端 | 通过；5.5s 样例 ASR 耗时 **0.69s**（约 8× 实时），无 CPU 回退 |
| 文件模式 | 中文识别 → DeepSeek 翻译 → SAPI 英文语音 → JSONL/WAV 全链路通过 |
| 麦克风模式 | 实测 35.9s 录音、9 段识别并逐段英译 |
| SSE / OBS | `/health`、`/overlay`、`/stream` 正常；中英文字幕事件均成功推送 |
| 静音幻听 | 6s 低噪静音输入 → 字幕文件 0 字节，不再出现幻觉字幕 |

---

## 13. 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| `Library cublas64_12.dll is not found` | 安装 CUDA 12 的 cuBLAS/cuDNN wheel，或接受 CPU/int8 自动回退 |
| `wheel filename invalid: Must have a version` | 不要重命名 wheel；保留完整文件名 |
| edge-tts 只有 `SentenceBoundary`、没有音频 | 本机网络/服务问题；默认改用 Windows 离线 SAPI |
| `Invalid device [PaErrorCode -9996]` | 设备不支持 16kHz/单声道；程序已按设备原生参数打开并自动重采样，若仍失败用 `SI_AUDIO__DEVICE` 指定设备 |
| 静音时出现固定乱码字幕 | 见「幻听治理」；调低/调高 `vad.energy_threshold` |
| 正常语句被过滤、漏字 | `SI_VAD__ENERGY_THRESHOLD` 调低，或 `SI_VAD__AGGRESSIVENESS=2` |
| 端口 5000 被占用 | `SI_OUTPUT__PORT=5001`，OBS 地址同步修改 |
| Hermes 终端里 venv 报 numpy ABI 错误 | 所有命令加 `PYTHONPATH=` 前缀 |

---

## 14. 已知限制

- 当前是**级联式**（ASR → 翻译 → TTS），不是端到端语音到语音模型；延迟约 1–2 秒，`engine: realtime` 接口预留但未实现。
- 固定为**中文 → 英文**的提示词；其他语种需改 `translator.system_prompt` 和 `asr.language`。
- 不做说话人分离（diarization），多人同时说话会混在一起。
- Windows SAPI 音质一般；追求自然音色可换 edge/openai TTS。
- 翻译记忆按**精确原文**匹配，轻微改写的句子不会命中缓存。

---

## 15. 开发

- 新增 provider：在对应子目录实现接口并用 `@register` 注册，补一个 pytest 用例。
- 改动后跑：`pytest -q tests` + `compileall` + `run.py --doctor`。
- 提交信息用 `feat:` / `fix:` / `docs:` 前缀，例如 `fix(asr): suppress silence hallucinations`。
- 本机安装与完整排错记录见 `README-SETUP.md`。

---

## 16. 许可

MIT License，沿用原仓库 `LICENSE`。
