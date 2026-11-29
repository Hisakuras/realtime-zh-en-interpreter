"""上限对比测试：Qwen3-ASR-0.6B + Qwen3-TTS-0.6B（CUDA torch）。
实时配置请用 --profile max（Qwen3-ASR-0.6B + Kokoro-82M）；本脚本测 Qwen TTS 的极限耗时。
Qwen3-TTS-0.6B 在本机必须用 float32 + do_sample=False，float16 会触发 CUDA assert。
"""
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent
ASR_DIR = ROOT / "models" / "Qwen3-ASR-0.6B"
TTS_DIR = ROOT / "models" / "Qwen3-TTS-12Hz-0.6B-CustomVoice"
WAV = ROOT / "test_zh.wav"

def mb(n): return round(n / 1024**2, 1)

def main():
    assert torch.cuda.is_available(), "CUDA unavailable"
    print("GPU:", torch.cuda.get_device_name(0),
          "total_MB:", mb(torch.cuda.get_device_properties(0).total_memory))
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    from qwen_asr import Qwen3ASRModel
    asr = Qwen3ASRModel.from_pretrained(
        str(ASR_DIR), dtype=torch.float16, device_map="cuda:0",
        max_inference_batch_size=1, max_new_tokens=256,
    )
    print(f"ASR loaded in {time.perf_counter()-t0:.1f}s, allocated={mb(torch.cuda.memory_allocated())}MB, peak={mb(torch.cuda.max_memory_allocated())}MB")

    t0 = time.perf_counter()
    from qwen_tts import Qwen3TTSModel
    tts = Qwen3TTSModel.from_pretrained(
        str(TTS_DIR), device_map="cuda:0", dtype=torch.float32,
        low_cpu_mem_usage=False,
    )
    print(f"TTS loaded in {time.perf_counter()-t0:.1f}s, allocated={mb(torch.cuda.memory_allocated())}MB, peak={mb(torch.cuda.max_memory_allocated())}MB")

    x, sr = sf.read(str(WAV), dtype="float32")
    assert sr == 16000
    t0 = time.perf_counter()
    results = asr.transcribe(audio=(x, 16000), language="Chinese")
    asr_text = results[0].text.strip()
    asr_s = time.perf_counter() - t0
    print(f"ASR: {asr_text}")
    print(f"ASR time={asr_s:.2f}s RTF={asr_s/(len(x)/sr):.2f}")

    en = "Welcome everyone to experience the speech recognition model launched by Damoyuan."
    t0 = time.perf_counter()
    wavs, tts_sr = tts.generate_custom_voice(
        text=en, language="English", speaker="Ryan", instruct="", do_sample=False
    )
    tts_s = time.perf_counter() - t0
    audio = np.asarray(wavs[0])
    sf.write(str(ROOT / "out_max_tts.wav"), audio, tts_sr)
    print(f"TTS: sample_rate={tts_sr} samples={len(audio)} duration={len(audio)/tts_sr:.2f}s time={tts_s:.2f}s RTF={tts_s/(len(audio)/tts_sr):.2f}")
    print(f"FINAL peak VRAM={mb(torch.cuda.max_memory_allocated())}MB reserved={mb(torch.cuda.memory_reserved())}MB")

if __name__ == "__main__":
    main()
