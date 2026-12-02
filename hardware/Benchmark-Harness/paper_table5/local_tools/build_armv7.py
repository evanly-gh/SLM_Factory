"""Build the paper_table5 binaries for a 32-bit ARM phone (armeabi-v7a), e.g. the Redmi 9A (Android 11, 32-bit userland).
No tracked file is edited: the ABI and the MNN flags are swapped in memory, then build_binaries.main() runs as usual
(same fetch, same PB_MARK / PB_IGNORE_EOS source patches, same output layout).
Usage: PB_WORK=<scratch dir> python local_tools/build_armv7.py --targets llama_cpu mnn --llama-march armv7-a --push --serial S"""
import os, shutil, sys, json
from datetime import datetime
PT5 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PT5); os.chdir(PT5)
import build_binaries as bb

def android_cmake_args(ndk, ninja):
    return ["-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja}",
            f"-DCMAKE_TOOLCHAIN_FILE={(ndk / 'build' / 'cmake' / 'android.toolchain.cmake').as_posix()}",
            "-DANDROID_ABI=armeabi-v7a", "-DANDROID_ARM_NEON=ON", f"-DANDROID_PLATFORM=android-{bb.ANDROID_API}",
            "-DCMAKE_BUILD_TYPE=Release"]

def build_mnn(ref, ndk, cmake, ninja, jobs):
    src, sha = bb.fetch("mnn", bb.REPOS["mnn"], bb.REFS[ref]["mnn"])
    bb.patch_mnn(src)
    bdir = bb.BUILD / f"mnn-{sha[:12]}-armv7"
    args = [*android_cmake_args(ndk, ninja), "-DANDROID_STL=c++_static", "-DMNN_USE_LOGCAT=false",
            "-DMNN_BUILD_BENCHMARK=ON", "-DMNN_USE_SSE=OFF", "-DMNN_BUILD_TEST=OFF",
            "-DMNN_BUILD_FOR_ANDROID_COMMAND=true", "-DNATIVE_LIBRARY_OUTPUT=.", "-DNATIVE_INCLUDE_OUTPUT=.",
            "-DMNN_BUILD_LLM=true", "-DMNN_OPENCL=false", "-DMNN_ARM82=OFF", "-DMNN_SME2=OFF", "-DMNN_KLEIDIAI=OFF"]
    bb.run([cmake, "-S", src, "-B", bdir, *args])
    bb.run([cmake, "--build", bdir, "-j", str(jobs), "--target", "llm_bench"])
    out = bb.OUT / ref / "mnn"
    shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
    shutil.copy2(bdir / "llm_bench", out / "llm_bench")
    libs = sorted({p.name: p for p in bdir.rglob("*.so")}.values(), key=lambda p: p.name)
    for so in libs: shutil.copy2(so, out / so.name)
    info = {"framework": "mnn", "target": "mnn", "ref": ref, "commit": sha, "abi": "armeabi-v7a", "cmake_args": args,
            "binaries": ["llm_bench"], "libs": [p.name for p in libs], "built": datetime.now().isoformat()}
    (out / "build_info.json").write_text(json.dumps(info, indent=1))
    return info

bb.android_cmake_args = android_cmake_args
bb.build_mnn = build_mnn
sys.argv = ["build_binaries.py"] + sys.argv[1:]
bb.main()
