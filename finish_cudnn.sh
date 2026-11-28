#!/usr/bin/env bash
# cudnn 旧文件被并发写入损坏，重新干净下载并自动安装、跑 GPU 测试
cd C:/Users/myril/realtime-zh-en-interpreter || exit 1
mkdir -p .wheels/named
OUT=".wheels/named/nvidia_cudnn_cu12-9.28.1.4-py3-none-win_amd64.whl"
URL="https://files.pythonhosted.org/packages/c7/bd/1d6709d2223e99f04079f16005f8ae6e11a14ee16b5eab6833686cf72fe1/nvidia_cudnn_cu12-9.28.1.4-py3-none-win_amd64.whl"
curl -L -C - --retry 20 --retry-delay 3 --retry-all-errors --connect-timeout 20 --max-time 3600 -o "$OUT" "$URL" >> cudnn_fresh.log 2>&1
PYTHONPATH= .venv/Scripts/python.exe -c "import zipfile; z=zipfile.ZipFile('$OUT'); assert z.testzip() is None; print('cudnn verified')" >> cudnn_fresh.log 2>&1 || exit 2
echo CUDNN_VERIFIED >> cudnn_fresh.log
PYTHONPATH= uv pip install --python .venv/Scripts/python.exe \
  .wheels/named/nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl \
  "$OUT" >> cudnn_fresh.log 2>&1
echo INSTALL_DONE >> cudnn_fresh.log
SI_ASR__DEVICE=cuda SI_ASR__COMPUTE_TYPE=int8 PYTHONPATH= .venv/Scripts/python.exe run.py --profile local --mode file --input test_zh.wav --output-dir out_gpu2 --no-sse >> cudnn_fresh.log 2>&1
echo GPU_TEST_DONE >> cudnn_fresh.log
