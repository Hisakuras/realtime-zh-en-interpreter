"""用「立体声混音」把 WAV 回放成麦克风输入，验证 mic 模式完整链路。"""
import os, subprocess, sys, time
import sounddevice as sd, soundfile as sf

ROOT = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(ROOT, "mic_sim.log")
env = dict(os.environ)
env["PYTHONPATH"] = ""
env["SI_ASR__DEVICE"] = "cuda"
env["SI_ASR__COMPUTE_TYPE"] = "int8"
env["SI_AUDIO__DEVICE"] = "立体声混音 (Realtek HD Audio Stereo input)"
with open(LOG, "w", encoding="utf-8") as f:
    p = subprocess.Popen(
        [sys.executable, "-u", "run.py", "--profile", "local", "--mode", "mic",
         "--output-dir", "out_micsim"],
        cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT,
    )
    try:
        time.sleep(5)                       # 等麦克风流启动
        x, sr = sf.read(os.path.join(ROOT, "test_zh.wav"), dtype="int16")
        print("playing test wav through default output:", len(x), "samples @", sr)
        sd.play(x, sr)
        sd.wait()
        time.sleep(8)                       # 等 VAD 断句 + LLM + TTS
    finally:
        p.terminate()
        try: p.wait(timeout=5)
        except subprocess.TimeoutExpired: p.kill(); p.wait()
print("=== mic sim log ===")
print(open(LOG, encoding="utf-8").read())
sub = os.path.join(ROOT, "out_micsim", "subtitles.jsonl")
print("=== subtitles ===")
print(open(sub, encoding="utf-8").read() if os.path.exists(sub) else "(no subtitles file)")
