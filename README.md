# Simul-Interpreter：实时中译英直播同传（OBS）

基于 `Hisakuras/realtime-zh-en-interpreter` 重构的插件化版本：本地 ASR + LLM 翻译 + TTS，输出 OBS 双语字幕和英文语音。原版单文件保留为 `simul_interpreter_openai.py`。

## 能力

- **VAD 端点切句**替代固定切片，partial/final 两阶段：partial 只刷字幕，final 才触发语音
- **插件化**：`asr` / `translator` / `tts` / `output` 四类 provider，`@register` 或 entry points 扩展
- **配置分层**：CLI > 环境变量 > `.env` > `configs/<profile>.yaml` > 默认值
- **翻译增强**：滚动上下文、命中式术语表、翻译记忆（重复原文跳过 API）
- **输出**：OBS 浏览器源（SSE 双语字幕）、本机字幕窗、字幕 JSONL + 语音 WAV
- **TTS**：Windows 离线 SAPI / edge-tts / OpenAI 兼容接口；GPU 缺运行库时自动回退 CPU/int8

## 快速开始

```bash
uv venv --python <python3.11路径> .venv
PYTHONPATH= uv pip install --python .venv/Scripts/python.exe -r requirements.txt
cp .env.example .env          # 填 SI_TRANSLATOR__API_KEY
PYTHONPATH= .venv/Scripts/python.exe run.py --doctor
PYTHONPATH= .venv/Scripts/python.exe run.py --profile local --mode mic
```

OBS 添加「浏览器」来源，URL 填 `http://localhost:5000/overlay`。文件测试：

```bash
PYTHONPATH= .venv/Scripts/python.exe run.py --profile local --mode file --input sample.wav
```

Windows 也可双击 `run.cmd`（前面加参数即可）。

## 配置

所有配置项支持 `SI_` 前缀 + 双下划线嵌套，如 `SI_ASR__DEVICE=cpu`、`SI_TRANSLATOR__MODEL=deepseek-chat`。
配置档：`default`、`local`（GPU+DeepSeek+SAPI）、`lowcost`（CPU、无 TTS）、`cloud`（OpenAI 兼容网关）。
术语表每行 `中文=English`，只会注入与当前文本命中的条目；翻译记忆为 JSONL，命中相同原文时不再调用 LLM。

## 插件

```python
from simul_interpreter.registry import register

@register("tts", "my_tts")
class MyTTS:
    def __init__(self, cfg): ...
    async def synthesize(self, text: str) -> bytes: ...   # 16kHz int16 PCM
```

放到 `plugins/*.py` 即自动加载；也可打包为 entry point 组 `simul_interpreter.plugins`。`--list-plugins` 查看注册表。

## 测试与状态

```bash
PYTHONPATH= .venv/Scripts/python.exe -m pytest -q tests
PYTHONPATH= .venv/Scripts/python.exe verify_http.py    # HTTP/SSE 自检
```

已实测：文件模式端到端、HTTP/SSE、单元测试。GPU/int8 需 CUDA 12 运行库，下载/安装脚本见 `fetch_and_test_gpu.sh`；未装时自动走 CPU/int8。真实麦克风同传效果需在麦克风前说话验证。

## 许可

MIT（沿用原仓库 LICENSE）。
