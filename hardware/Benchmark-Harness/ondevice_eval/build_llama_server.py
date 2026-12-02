"""Cross-compile llama-server (Android arm64) from the paper's pinned llama.cpp, for on-device accuracy runs.

Same commit, NDK, -march and OpenCL/Adreno settings as paper_table5/build_binaries.py::build_llama. The only
differences are -DLLAMA_BUILD_SERVER=ON and the llama-server target. It writes into its own build and output
folders (out/<ref>/llama_cpu_server, llama_gpu_server), so the llama-bench binaries behind the existing results
are not touched, and nothing in paper_table5 is modified.

  python3 build_llama_server.py                 # both, pinned (eadc418)
  python3 build_llama_server.py --targets cpu   # or gpu
"""
import argparse
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

PT5 = Path(__file__).resolve().parent.parent / "paper_table5"  # Benchmark-Harness/paper_table5
sys.path.insert(0, str(PT5))
import build_binaries as bb  # noqa: E402
from common import REFS, REPOS  # noqa: E402


def build_server(ref, ndk, cmake, ninja, jobs, gpu, march=bb.DEFAULT_MARCH):
    src, sha = bb.fetch("llama.cpp", REPOS["llama.cpp"], REFS[ref]["llama.cpp"])
    bb.patch_llama(src)  # idempotent; the llama-bench PB_MARK edit is irrelevant to llama-server
    target = "llama_gpu_server" if gpu else "llama_cpu_server"
    bdir = bb.BUILD / f"{target}-{sha[:12]}-{march.replace('+', '_')}"
    flags = f"-march={march}"
    args = [*bb.android_cmake_args(ndk, ninja), f"-DCMAKE_C_FLAGS={flags}", f"-DCMAKE_CXX_FLAGS={flags}",
            "-DGGML_OPENMP=OFF", "-DGGML_LLAMAFILE=OFF", "-DBUILD_SHARED_LIBS=OFF", "-DLLAMA_CURL=OFF",
            "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_SERVER=ON"]
    if gpu:
        headers, lib = bb.build_opencl_sdk(ndk, cmake, ninja)
        args += ["-DGGML_OPENCL=ON", "-DGGML_OPENCL_USE_ADRENO_KERNELS=ON", "-DGGML_OPENCL_EMBED_KERNELS=ON",
                 f"-DOpenCL_INCLUDE_DIR={headers.as_posix()}", f"-DOpenCL_LIBRARY={lib.as_posix()}"]
    bb.run([cmake, "-S", src, "-B", bdir, *args])
    bb.run([cmake, "--build", bdir, "-j", str(jobs), "--target", "llama-server"])
    out = bb.OUT / ref / target
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    shutil.copy2(bdir / "bin" / "llama-server", out / "llama-server")
    info = {"framework": "llama.cpp", "target": target, "ref": ref, "commit": sha, "cmake_args": args,
            "binaries": ["llama-server"], "built": datetime.now().isoformat()}
    (out / "build_info.json").write_text(json.dumps(info, indent=1))
    return info, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", choices=list(REFS), default="pinned")
    ap.add_argument("--targets", nargs="+", choices=["cpu", "gpu"], default=["cpu", "gpu"])
    ap.add_argument("--jobs", type=int, default=max(2, (os.cpu_count() or 4) - 1))
    a = ap.parse_args()
    ndk, cmake, ninja = bb.find_ndk(), bb.find_build_tool("cmake"), bb.find_build_tool("ninja")
    print(f"NDK {ndk}\ncmake {cmake}\nninja {ninja}")
    for t in a.targets:
        info, out = build_server(a.ref, ndk, cmake, ninja, a.jobs, gpu=(t == "gpu"))
        print(f"[DONE] {t}: llama.cpp {info['commit'][:12]} -> {out}")
