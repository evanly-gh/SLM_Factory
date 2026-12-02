#!/bin/zsh
# Build a static macOS llama-quantize from the pinned llama.cpp source in third_party/src/ (no Metal/BLAS, system libs only).
# Usage: local_tools/build_host_quantize.sh <pinned|head>
# Output: third_party/host_tools/<ref>/llama-quantize   (pass it to prepare_models.py via --quantize-bin)
# pinned = paper commit eadc4184caee, head = S23 head commit 9c2e0e491a82. Sources are fetched by build_binaries.py if missing.
set -e
REF=${1:?usage: build_host_quantize.sh <pinned|head>}
PT5=${0:A:h:h}
case $REF in
  pinned) SHA=eadc4184caee ;;
  head)   SHA=9c2e0e491a82 ;;
  *) echo "ref must be pinned or head"; exit 2 ;;
esac
SRC=$PT5/third_party/src/llama.cpp-$SHA
[ -d $SRC ] || { echo "missing $SRC (run build_binaries.py --ref $REF first to fetch it)"; exit 1; }
OUT=$PT5/third_party/host_tools/$REF
CMAKE=${CMAKE:-$(command -v cmake || echo $HOME/Library/Android/sdk/cmake/4.1.2/bin/cmake)}
mkdir -p $OUT
$CMAKE -S $SRC -B $OUT/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_METAL=OFF -DGGML_BLAS=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF
$CMAKE --build $OUT/build -j 8 --target llama-quantize
cp $OUT/build/bin/llama-quantize $OUT/llama-quantize
echo "built $OUT/llama-quantize"
otool -L $OUT/llama-quantize | tail -n +2
