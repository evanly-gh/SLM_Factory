"""Run a paper_table5 script with the `head` ref pinned to the S23 head-session commits
(llama.cpp 9c2e0e4, MNN a8ec497, from results/slm_pool_s23_head/session.json) instead of the moving `master`.
No tracked file is edited: REFS is mutated in memory before the script starts.
Usage: python local_tools/pin_head.py <script.py> [args...]   (run from anywhere; script is looked up in paper_table5/)"""
import os, runpy, sys
PT5 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PT5)
import common
common.REFS["head"] = {"llama.cpp": "9c2e0e491a822adae1f0b1c831adb4160057d24f",
                       "mnn": "a8ec49781e191d7b94e31974210b34010a02ec1e"}
os.chdir(PT5)
script = os.path.join(PT5, sys.argv[1])
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
