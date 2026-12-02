#!/bin/zsh
# Prepare the four paper models for the OnePlus 15 replication (pinned refs, llama.cpp Q4_0 + MNN 4-bit, paper-default MNN recipe),
# one model at a time, deleting each model's Hugging Face download and F16 intermediate afterwards to stay inside the disk budget.
# Needs the host quantizer first:  local_tools/build_host_quantize.sh pinned
set -e
PT5=${0:A:h:h}
ROOT=${PT5:h:h}
PY=${PB_PYTHON:-$ROOT/.venv_pb/bin/python}
QB=${PB_QUANTIZE_BIN:-$PT5/third_party/host_tools/pinned/llama-quantize}
cd $PT5
prep() { $PY prepare_models.py --models "$@" --quantize-bin $QB; }
clean() {  # $1 = model name; remove F16 intermediate and its HF download
  rm -f models/gguf/$1-f16.gguf
  rm -rf $PT5/models/hf/*
  df -h $ROOT | tail -1
}
for m in llama3.2-1b llama3.2-3b qwen2.5-1.5b; do
  echo "=== $m ($(date +%H:%M:%S))"
  prep $m --gguf Q4_0 --mnn 4
  clean $m
done
echo "=== qwen2.5-7b gguf ($(date +%H:%M:%S))"
prep qwen2.5-7b --gguf Q4_0
rm -f models/gguf/qwen2.5-7b-f16.gguf; df -h $ROOT | tail -1   # F16 first, HF dir is still needed for the MNN export
echo "=== qwen2.5-7b mnn ($(date +%H:%M:%S))"
prep qwen2.5-7b --mnn 4
clean qwen2.5-7b
echo "=== PREP DONE ($(date +%H:%M:%S))"
