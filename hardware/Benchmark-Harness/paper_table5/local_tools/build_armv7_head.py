"""Build the paper_table5 HEAD-ref binaries (pinned to the S23 head commits) for armeabi-v7a (Redmi 9A).
Usage: PB_WORK=<scratch dir> python local_tools/build_armv7_head.py --ref head --targets llama_cpu mnn --llama-march armv7-a [--push --serial S]"""
import os, runpy, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import common
common.REFS["head"] = {"llama.cpp": "9c2e0e491a822adae1f0b1c831adb4160057d24f",
                       "mnn": "a8ec49781e191d7b94e31974210b34010a02ec1e"}
runpy.run_path(os.path.join(HERE, "build_armv7.py"), run_name="__main__")
