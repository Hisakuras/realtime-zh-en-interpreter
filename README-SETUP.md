# Simul-Interpreter 方案 B 配置说明（本机已装好）

## 位置与环境
- 项目：`C:\Users\myril\realtime-zh-en-interpreter`（原仓库已 clone，原版单文件保留）
- 虚拟环境：`.venv`，Python 3.11.15（独立，不污染 Hermes/D 盘 Python）
- 依赖：faster-whisper 1.2.1 + ctranslate2 4.9.1（检测到 1 块 CUDA 设备）、Flask、OpenAI SDK、pydantic-settings、webrtcvad、sounddevice、edge-tts
- ASR 模型：`Systran/faster-whisper-small` 已下载到 `~/.cache/huggingface`
- API Key：从本机 `~/.deepseek/secrets/secrets.json` 自动写入 `.env`，不显示在聊天里

## 启动
```bash
cd C:/Users/myril/realtime-zh-en-interpreter
PYTHONPATH= .venv/Scripts/python.exe run.py --doctor
PYTHONPATH= .venv/Scripts/python.exe run.py --profile local --mode mic
```
OBS 浏览器源填 `http://localhost:5000/overlay`。`out/subtitles.jsonl` 是双语字幕，`out/speech.wav` 是英文语音。

文件测试（16kHz 单声道 wav）：
```bash
PYTHONPATH= .venv/Scripts/python.exe run.py --profile local --mode file --input test_zh.wav
```

## 配置优先级
CLI 参数 > 环境变量 > `.env` > `configs/<profile>.yaml` > 默认值。
环境变量用 `SI_` 前缀、双下划线嵌套，例如 `SI_ASR__DEVICE=cpu`、`SI_TRANSLATOR__MODEL=deepseek-chat`。
配置档：`local`（GPU ASR + DeepSeek + 本地 TTS）、`lowcost`（CPU + 无 TTS）、`cloud`（OpenAI 兼容网关）。

## 插件
四个接口：`asr` / `translator` / `tts` / `output`，用 `@register(kind, name)` 注册；
外部插件可放 `plugins/*.py` 或打包为 entry point 组 `simul_interpreter.plugins`。
`--list-plugins` 查看当前已注册插件。

## 已知限制
- edge-tts 在本机网络下只能拿到 SentenceBoundary、无音频；默认改用 Windows 离线 SAPI（Microsoft Zira Desktop，英文；中文 Huihui）。
- VAD 切句 + 逐段翻译仍非端到端同传，端到端延迟约 1~2 秒；`gpt-realtime-translate` 插件接口预留但未实现。
- 本机 GTX 1660 SUPER 算力 7.5（Turing）：ctranslate2 不接受 float16 / int8_float16，GPU 模式用 `int8`；缺 CUDA 运行库时自动回退 CPU/int8。

## 已修正的错误记录（实测）
1. `.env` 不被读取 → 配置分层改为 pydantic-settings，密钥写入 `.env` 生效。
2. 固定 0.7s 切片断句碎 → WebRTC VAD 端点切句 + partial/final 两阶段。
3. 文件结束丢最后一句 → EOF 冲刷剩余语音段。
4. 翻译未完成就退出 → 显式 pending 计数，归零后才取消任务。
5. 插件注册表为空 → 初始化时先导入内置 provider 模块。
6. 麦克风回调读 `t.inputTime` 报 AttributeError → 改用 `loop.time()`。
7. 音频队列满抛 `QueueFull` → 改为丢弃最旧块。
8. edge-tts 无音频字节 → 默认切 Windows 离线 SAPI。
9. GPU 缺 `cublas64_12.dll` → 后台断点续传下载 nvidia-cublas/cudnn wheel，装好后由 `fetch_and_test_gpu.sh` 自动跑 GPU 测试；在此之前 CPU/int8 可用。

## 已验证 / 待验证
- 已验证：文件模式端到端（中文 ASR → DeepSeek 翻译 → SAPI 英文语音 → JSONL/WAV）、HTTP `/health`、`/overlay`、`/stream`（SSE 心跳）、单元测试 3/3。
- 已验证：GPU/int8 推理——`nvidia-cublas-cu12==12.9.2.10` + `nvidia-cudnn-cu12==9.28.1.4` 从本地 wheel 安装成功；`SI_ASR__DEVICE=cuda SI_ASR__COMPUTE_TYPE=int8` 文件模式端到端跑通，无「切换 CPU/int8」回退；5.5s 样例 ASR 耗时 0.69s。
- 已验证：OBS 字幕推送链路——修复 `bus.subscribe` 回调订阅错误，脚本模拟浏览器源连接 `/stream`，中文/英文字幕事件均正常推送。
- 已验证：真实麦克风同传——`--mode mic` 录音 35.9s，识别 9 段并逐段英译（例：「喂喂喂能听到吗」→「Hello, hello, can you hear me?」），TTS 输出 `speech.wav`。
- 幻听治理：`condition_on_previous_text=false` 切断上文依赖；VAD  aggressiveness 3 + `min_speech_ms=400` + `energy_threshold=200`（int16 RMS）滤掉底噪；Whisper 另设 `no_speech_threshold` / `log_prob_threshold` / `compression_ratio_threshold`。若麦克风很安静导致漏字，可调低 `vad.energy_threshold`。

## 0.6B 高性能配置（max profile）
运行：`PYTHONPATH= .venv-max/Scripts/python.exe run.py --profile max --mode file --input test_zh.wav --output-dir out_max06 --no-sse`

- 组件：`Qwen3-ASR-0.6B`（float16 / cuda:0）+ DeepSeek 翻译 + `Kokoro-82M`（`af_heart`）英文 TTS；均在 `.venv-max` 中，不污染稳定 `.venv`。
- 实测：5.5s 样例 ASR 2.17s / RTF 0.39，识别「达摩院」比 faster-whisper-small 更准；Kokoro RTF≈1.0（接近实时）；冷启动总耗时约 38s，主要是 ASR 加载 20s。
- 显存：ASR 加载约 1.5GB，ASR+Kokoro 约 3GB；1.7B 模型已被用户删除，不再作为默认。
- Qwen3-TTS-0.6B 备选：本机 float16 会触发 CUDA assert，必须 `dtype=float32` + `do_sample=False`，RTF≈3.9，无法实时；脚本 `test_max_limit.py` 可复现该上限。
- `.env` 中原有的 `SI_TTS__PROVIDER=sapi` 已移除，避免覆盖 profile 的 `tts.provider`；默认 profile 仍走 SAPI。

