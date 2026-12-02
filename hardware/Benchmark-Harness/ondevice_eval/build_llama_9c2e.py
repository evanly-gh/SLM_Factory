"""Build llama-server (cpu+gpu) at the Phase 1 head pin 9c2e0e4 into third_party/out_9c2e0e4/head (leaves out/head = e09a78a untouched)."""
import sys
from pathlib import Path
PT5 = Path(__file__).resolve().parent.parent / "paper_table5"
sys.path.insert(0, str(PT5))
import build_binaries as bb
import common
import build_llama_server as bs
SHA = "9c2e0e491a822adae1f0b1c831adb4160057d24f"
common.REFS["head"]["llama.cpp"] = SHA
bs.REFS = common.REFS
bb.OUT = bb.THIRD_PARTY / "out_9c2e0e4"
_orig = bb.android_cmake_args
bb.android_cmake_args = lambda *a, **k: [*_orig(*a, **k), "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_UI=OFF"]  # no embedded web UI (its HF assets do not match this commit); inference unaffected
ndk, cmake, ninja = bb.find_ndk(), bb.find_build_tool("cmake"), bb.find_build_tool("ninja")
for gpu in (False, True):
    info, out = bs.build_server("head", ndk, cmake, ninja, 8, gpu=gpu)
    print(f"[DONE] gpu={gpu}: {info['commit'][:12]} -> {out}", flush=True)
