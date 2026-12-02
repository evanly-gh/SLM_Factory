#!/usr/bin/env bash
# Build the on-phone MNN accuracy driver (mnn_eval_driver.cpp) against a clean MNN source tree.
#   build_mnn.sh <commit> <label>     e.g.  build_mnn.sh 510ac8f15d10 pinned     (needs Phase 1's third_party/src/mnn-fetch clone)
# Source goes to ~/mnn_runtime/MNN-<commit>, the Android arm64 build to ~/mnn_runtime/MNN-<commit>/build_android
# (libMNN.so with the LLM engine and OpenCL inside, plus mnn_eval_driver). Same flags for every commit.
set -euo pipefail
COMMIT=$1; LABEL=${2:-$1}
HERE=$(cd "$(dirname "$0")" && pwd)
FETCH="$HERE/../paper_table5/third_party/src/mnn-fetch"
SRC="$HOME/mnn_runtime/MNN-$COMMIT"
NDK="${ANDROID_NDK:-$HOME/Library/Android/sdk/ndk/27.2.12479018}"
if [ ! -f "$SRC/CMakeLists.txt" ]; then mkdir -p "$SRC"; git -C "$FETCH" archive "$COMMIT" | tar -x -C "$SRC"; fi
cp "$HERE/mnn_eval_driver.cpp" "$SRC/transformers/llm/engine/demo/"
python3 - "$SRC" <<'PY'
import sys
p = sys.argv[1] + "/transformers/llm/engine/CMakeLists.txt"
s = open(p).read()
if "mnn_eval_driver" not in s:
    a = "    target_link_libraries(llm_demo ${LLM_DEPS})\n"
    assert a in s, "llm_demo link line not found"
    s = s.replace(a, a + "    add_executable(mnn_eval_driver ${CMAKE_CURRENT_LIST_DIR}/demo/mnn_eval_driver.cpp)\n"
                  "    target_include_directories(mnn_eval_driver PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../../../3rd_party)\n"
                  "    target_link_libraries(mnn_eval_driver ${LLM_DEPS})\n", 1)
    open(p, "w").write(s)
PY
mkdir -p "$SRC/build_android" && cd "$SRC/build_android"
cmake .. -G Ninja -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" -DCMAKE_BUILD_TYPE=Release \
  -DANDROID_ABI=arm64-v8a -DANDROID_STL=c++_static -DANDROID_NATIVE_API_LEVEL=android-28 -DMNN_USE_LOGCAT=false \
  -DMNN_BUILD_FOR_ANDROID_COMMAND=true -DMNN_LOW_MEMORY=ON -DMNN_OPENCL=ON -DMNN_ARM82=ON -DMNN_SUPPORT_TRANSFORMER_FUSE=ON \
  -DMNN_BUILD_LLM=ON -DMNN_BUILD_LLM_OMNI=OFF -DLLM_SUPPORT_HTTP_RESOURCE=OFF -DMNN_SEP_BUILD=OFF -DMNN_BUILD_TEST=OFF \
  -DMNN_BUILD_OPENCV=OFF -DMNN_IMGCODECS=OFF -DMNN_USE_SSE=OFF -DMNN_BUILD_CONVERTER=OFF > ../configure.log 2>&1
ninja mnn_eval_driver > ../build.log 2>&1
echo "built $LABEL ($COMMIT): $(ls -la mnn_eval_driver libMNN.so | awk '{print $5, $9}' | tr '\n' ' ')"
