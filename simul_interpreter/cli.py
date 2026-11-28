from __future__ import annotations
import argparse
import asyncio
import os
import platform
import subprocess
import sys
from .config import load_settings, ROOT
from .pipeline import Pipeline
from .registry import REGISTRY, load_plugins

def doctor(cfg) -> None:
    print("== 环境自检 ==")
    print("Python:", sys.version.split()[0], "| OS:", platform.platform())
    print("项目目录:", ROOT)
    try:
        import ctranslate2
        print("GPU(ctranslate2):", ctranslate2.get_cuda_device_count(), "个")
    except Exception as e:
        print("GPU(ctranslate2): 不可用", e)
    try:
        import sounddevice as sd
        ins = [(i, d["name"]) for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]
        print("输入设备:", ins[:6])
    except Exception as e:
        print("输入设备: 不可用", e)
    try:
        out = subprocess.run([cfg.tts.ffmpeg, "-version"], capture_output=True, text=True, timeout=10)
        print("FFmpeg:", out.stdout.splitlines()[0])
    except Exception as e:
        print("FFmpeg: 不可用", e)
    print("ASR:", cfg.asr.provider, cfg.asr.model, cfg.asr.device, cfg.asr.compute_type)
    print("LLM:", cfg.translator.model, "@", cfg.translator.base_url, "key_set=", bool(cfg.translator.api_key))
    print("TTS:", cfg.tts.provider, cfg.tts.voice, "enabled=", cfg.tts.enabled)
    print("OBS:", f"http://localhost:{cfg.output.port}/overlay")
    print("插件:", load_plugins())

def main() -> None:
    ap = argparse.ArgumentParser(prog="simul-interpreter")
    ap.add_argument("--profile", default="default", help="配置档: default/local/lowcost/cloud")
    ap.add_argument("--mode", choices=["mic", "file"], help="输入源")
    ap.add_argument("--input", help="file 模式的 16kHz wav 文件")
    ap.add_argument("--output-dir", help="输出目录")
    ap.add_argument("--asr-device", help="覆盖 ASR 设备 cuda/cpu")
    ap.add_argument("--tts", choices=["sapi", "edge", "openai", "none"], help="覆盖 TTS 插件")
    ap.add_argument("--no-sse", action="store_true", help="不启动 OBS HTTP 服务")
    ap.add_argument("--doctor", action="store_true")
    ap.add_argument("--list-plugins", action="store_true")
    args = ap.parse_args()

    cfg = load_settings(args.profile)
    if args.mode: cfg.mode = args.mode
    if args.input: cfg.input_file = args.input
    if args.output_dir: cfg.output_dir = args.output_dir
    if args.asr_device: cfg.asr.device = args.asr_device
    if args.tts:
        cfg.tts.enabled = args.tts != "none"
        cfg.tts.provider = "none" if args.tts == "none" else args.tts
    if args.no_sse: cfg.output.sse = False

    if args.doctor:
        doctor(cfg)
        return
    if args.list_plugins:
        load_plugins()
        for kind, items in REGISTRY.items():
            print(kind + ":", ", ".join(items))
        return
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    asyncio.run(Pipeline(cfg).run())

if __name__ == "__main__":
    main()
