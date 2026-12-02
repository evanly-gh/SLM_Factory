"""Autonomous driver: whole eval set on one backend (llama.cpp llama-server), one task after the other.

  python3 run_full.py [--cell cpu|gpu] [--tasks ner_bc5cdr ...]     # default: cpu, all ten, quickest first; resumable, safe to re-run
Outputs: ondevice_full/<task>/out_<cell>/{outputs.jsonl,server.log,result.json}

Build per task: pinned (paper eadc418) wherever it can run and fully offload the model; head (upstream master) otherwise.
CPU: head only for Qwen3.5 (pinned cannot load it). GPU: head for Qwen3.5 and for sms_spam (Q4_K_M only partly offloads on pinned).
"""
import argparse
import subprocess
import sys
import time

import ondevice_task as o
import run_all as r

ORDER = ["ner_bc5cdr", "goemotions", "sms_spam", "calendar_json", "dialogsum", "multiconer", "gec_bea19", "xlam_bfcl", "clinc150", "topv2"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=ORDER)
    ap.add_argument("--cell", choices=["cpu", "gpu"], default="cpu")
    a = ap.parse_args()
    for name in a.tasks:
        t = o.T(name)
        ref = "head" if "Qwen3.5" in t.gguf or (a.cell == "gpu" and name == "sms_spam") else "pinned"
        print(f"\n===== {name} FULL  model={t.model_name}  llama.cpp={ref}  {a.cell}  start {r.now()} =====", flush=True)
        if not (t.out_dir / "prompts_full.jsonl").exists():
            subprocess.run([sys.executable, "ondevice_task.py", "prepare", "--task", name, "--full"], check=True)
        if not (t.gguf_local.exists() and t.bytes and t.gguf_local.stat().st_size == t.bytes):
            try:
                r.fetch(t)
            except Exception as e:
                print(f"[{r.now()}] FETCH FAILED {name}: {e}", flush=True)
                continue
        for attempt in range(1, 4):
            print(f"--- {name} {a.cell} attempt {attempt} start {r.now()}", flush=True)
            p = subprocess.run([sys.executable, "-u", "ondevice_task.py", "run", "--task", name, "--cell", a.cell, "--ref", ref, "--full"])
            print(f"--- {name} {a.cell} attempt {attempt} finish {r.now()} rc={p.returncode}", flush=True)
            if p.returncode == 0:
                break
            time.sleep(30)
        subprocess.run(["adb", "-s", o.SERIAL, "shell", f"rm -f {o.DEV}/models/{t.model_name}"])
        t.gguf_local.unlink(missing_ok=True)  # the Mac copy is re-fetchable; keeps the disk from filling up
        print(f"===== {name} done {r.now()} =====", flush=True)
