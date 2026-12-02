"""Autonomous driver: for each task, fetch its GGUF from Hyak, run the 50-question pass on CPU then GPU, delete the model.

  python3 run_all.py [--tasks clinc150 goemotions ...]   # default: all nine, quickest first
Progress goes to stdout (tee it); each task's outputs land in ondevice/<task>/out_{cpu,gpu}/.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import ondevice_task as o

ORDER = ["clinc150", "goemotions", "multiconer", "topv2", "xlam_bfcl", "gec_bea19", "dialogsum", "calendar_json", "ner_bc5cdr"]
HYAK = os.environ.get("ONDEVICE_HYAK_ROOT", "/gscratch/<group>/<user>/SLM_Factory")  # factory checkout on Hyak
ssh = ["ssh", "-T", "-o", f"ControlPath={Path.home()}/.ssh/cm-hyak", "-o", "ControlMaster=no", os.environ.get("ONDEVICE_SSH_TARGET", "user@klone.hyak.uw.edu")]  # set ONDEVICE_SSH_TARGET=<your login>@klone.hyak.uw.edu


def now():
    return time.strftime("%H:%M:%S")


def fetch(t):
    t.gguf_local.parent.mkdir(parents=True, exist_ok=True)
    size = subprocess.run(ssh + [f"stat -c %s {HYAK}/artifacts/gguf/{t.gguf}"], capture_output=True, text=True).stdout.strip()
    if t.gguf_local.exists() and str(t.gguf_local.stat().st_size) == size:
        return
    print(f"[{now()}] fetching {t.gguf} ({size} B)", flush=True)
    with open(t.gguf_local, "wb") as f:
        subprocess.run(ssh + [f"cat {HYAK}/artifacts/gguf/{t.gguf}"], stdout=f, check=True)
    assert str(t.gguf_local.stat().st_size) == size, "short download"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=ORDER)
    ap.add_argument("--cells", nargs="+", default=["cpu", "gpu"])
    a = ap.parse_args()
    for name in a.tasks:
        t = o.T(name)
        ref = "head" if t.base == "hybrid" and "Qwen3.5" in t.gguf else "pinned"
        print(f"\n===== {name}  model={t.model_name}  llama.cpp={ref}  start {now()} =====", flush=True)
        try:
            fetch(t)
        except Exception as e:
            print(f"[{now()}] FETCH FAILED {name}: {e}", flush=True)
            continue
        for cell in a.cells:
            print(f"--- {name} {cell} start {now()}", flush=True)
            r = subprocess.run([sys.executable, "-u", "ondevice_task.py", "run", "--task", name, "--cell", cell, "--ref", ref])
            print(f"--- {name} {cell} finish {now()} rc={r.returncode}", flush=True)
        subprocess.run(["adb", "-s", o.SERIAL, "shell", f"rm -f {o.DEV}/models/{t.model_name}"])
        t.gguf_local.unlink(missing_ok=True)
        print(f"===== {name} done {now()} =====", flush=True)
