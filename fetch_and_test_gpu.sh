#!/usr/bin/env bash
# 断点续传下载 CUDA 运行库 wheel，装好后自动跑 GPU 端到端测试
cd C:/Users/myril/realtime-zh-en-interpreter || exit 1
mkdir -p .wheels
CU_URL="https://files.pythonhosted.org/packages/20/e2/fc9a0e985249d873150276d5afb02e39a66817fedbf1a385724393e505ed/nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl"
CN_URL="https://files.pythonhosted.org/packages/c7/bd/1d6709d2223e99f04079f16005f8ae6e11a14ee16b5eab6833686cf72fe1/nvidia_cudnn_cu12-9.28.1.4-py3-none-win_amd64.whl"
for pair in "$CU_URL|.wheels/cublas.whl" "$CN_URL|.wheels/cudnn.whl"; do
  url="${pair%%|*}"; out="${pair##*|}"
  expected=$(curl -sLI --max-time 30 "$url" | grep -i '^content-length:' | tail -1 | tr -d '\r' | awk '{print $2}')
  echo "START $out expected=$expected" >> wheels2.log
  while [ "$(stat -c%s "$out" 2>/dev/null || echo 0)" -lt "$expected" ]; do
    curl -L -C - --retry 10 --retry-delay 3 --retry-all-errors --connect-timeout 20 --max-time 3600 -o "$out" "$url" >> wheels2.log 2>&1
    sleep 5
  done
  echo "DONE $out size=$(stat -c%s "$out")" >> wheels2.log
done
echo WHEELS_READY >> wheels2.log
mkdir -p .wheels/named
cp .wheels/cublas.whl .wheels/named/nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl
cp .wheels/cudnn.whl .wheels/named/nvidia_cudnn_cu12-9.28.1.4-py3-none-win_amd64.whl
PYTHONPATH= uv pip install --python .venv/Scripts/python.exe .wheels/named/nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl .wheels/named/nvidia_cudnn_cu12-9.28.1.4-py3-none-win_amd64.whl >> gpu_finish.log 2>&1
echo INSTALL_DONE >> gpu_finish.log
SI_ASR__DEVICE=cuda SI_ASR__COMPUTE_TYPE=int8 PYTHONPATH= .venv/Scripts/python.exe run.py --profile local --mode file --input test_zh.wav --output-dir out_gpu --no-sse >> gpu_finish.log 2>&1
echo GPU_TEST_DONE >> gpu_finish.log
