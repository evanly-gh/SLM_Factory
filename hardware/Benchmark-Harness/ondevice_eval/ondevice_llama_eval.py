"""On-device accuracy pass for the sms_spam fine-tuned GGUF, through llama-server on the phone (llama.cpp eadc418).

  python3 ondevice_llama_eval.py run --cell cpu     # -ngl 0   (all layers on the CPU)
  python3 ondevice_llama_eval.py run --cell gpu     # -ngl 99  (OpenCL; Q4_K_M has no OpenCL matmul at eadc418, so
                                                    #           most matmuls fall back to the CPU: label it partial)
  python3 ondevice_llama_eval.py compare out/cpu/outputs.jsonl out/gpu/outputs.jsonl
  python3 ondevice_llama_eval.py run --cell cpu --dry-run   # print the adb commands, touch nothing

Accuracy only: no energy, no cool-down gate, no airplane mode. The Mac renders nothing here; it sends the exact prompt
strings in prompts_50.jsonl (ChatML + empty think block, as the Hyak eval does) to /completion with greedy decoding,
n_predict 50, stop <|im_end|>, no prompt cache. The phone must stay awake: keep the screen on or plug it in.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# frozen eval sets (dataset rows; not distributed): <run>/eval_set.json from each factory run directory
EVAL_SETS = Path(os.environ.get("ONDEVICE_EVAL_SETS", ROOT / "eval_sets"))
PT5 = Path(__file__).resolve().parent.parent / "paper_table5"
sys.path.insert(0, str(ROOT))

SERIAL = os.environ.get("ONDEVICE_SERIAL", "")  # adb serial: USB serial or <phone-ip>:5555
DEV = "/data/local/tmp/paper_bench"
MODEL_NAME = "ft-sms-spam-qwen3-1.7b-q4_k_m.gguf"
MODEL_LOCAL = PT5 / "models" / "gguf" / MODEL_NAME
MODEL_BYTES = 1282438912
EVAL_SET = EVAL_SETS / "slm-sms-spam-ablation-nostop-l40s-40105478/eval_set.json"
PROMPTS = ROOT / "ondevice/sms_spam/prompts_50.jsonl"
N_PREDICT, N_CTX, PORT = 50, 1024, 8080
SPECIAL_FIRST_TOKEN = 151644  # <|im_start|> in the Qwen3 vocabulary


def adb(*a, check=False, timeout=600):
    r = subprocess.run(["adb", "-s", SERIAL, *a], capture_output=True, text=True, timeout=timeout)
    if check and r.returncode:
        sys.exit(f"adb {' '.join(a)} failed: {r.stderr.strip()[-300:]}")
    return r.stdout.strip()


def http(path, payload=None, timeout=300):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
                                 data=None if payload is None else json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def score(rows, outputs):
    """Same extraction and F1 as the repo; the positive class is forced to `spam` (the 25/25 sample ties the counts)."""
    from types import SimpleNamespace
    from eval.metrics import binary_f1
    from eval.scorers import classification as scorer
    ex = json.loads(EVAL_SET.read_text())["examples"]
    es = SimpleNamespace(all=[ex[r["src_i"]] for r in rows], task="sms_spam")
    preds = scorer.extract_predictions([outputs[r["i"]] for r in rows], es)
    gold = [r["gold"] for r in rows]
    f1_spam = binary_f1(preds, gold, "spam")
    f1_ham = binary_f1(preds, gold, "ham")
    conf = {f"gold_{g}__pred_{p}": sum(1 for a, b in zip(gold, preds) if a == g and b == p)
            for g in ("spam", "ham") for p in ("spam", "ham", scorer._UNKNOWN_LABEL)}
    return {"n": len(rows), "spam_f1": round(f1_spam, 4), "ham_f1": round(f1_ham, 4),
            "accuracy": round(sum(a == b for a, b in zip(gold, preds)) / len(rows), 4),
            "extraction_failed": sum(p == scorer._UNKNOWN_LABEL for p in preds), "confusion": conf}, preds


def server_log_facts(log):
    facts = {}
    for key, pat in {"offloaded": r"offloaded (\d+)/(\d+) layers", "graph_splits": r"graph splits = (\d+)",
                     "build": r"build: (\d+ \([0-9a-f]+\))", "n_ctx": r"n_ctx\s*=\s*(\d+)"}.items():
        m = re.search(pat, log)
        facts[key] = m.group(0) if m else None
    facts["opencl_device"] = next((l.strip() for l in log.splitlines() if "ggml_opencl" in l and "device" in l.lower()), None)
    return facts


def run(a):
    global SERIAL
    SERIAL = a.serial
    ngl = 0 if a.cell == "cpu" else 99
    bdir = f"{DEV}/pinned/llama_{a.cell}_server"
    binary = PT5 / "third_party" / "out" / "pinned" / f"llama_{a.cell}_server" / "llama-server"
    model = f"{DEV}/models/{MODEL_NAME}"
    # setsid + all three fds redirected, as the harness does for its background loads: otherwise `adb shell` never returns.
    # LD_LIBRARY_PATH goes to llama-server only (via `env`): set in front of `nohup`/`sh` it breaks their own library loading.
    srv = (f"setsid sh -c 'cd {bdir} && exec env LD_LIBRARY_PATH=.:/vendor/lib64 ./llama-server -m {model} --host 127.0.0.1 "
           f"--port 8080 -c {N_CTX} -ngl {ngl} --parallel 1 --no-warmup > /data/local/tmp/llama_server_{a.cell}.log 2>&1' "
           f"< /dev/null > /dev/null 2>&1 &")
    rows = [json.loads(l) for l in open(a.prompts)]
    if a.dry_run:
        print(f"push {binary} -> {bdir}/\nmodel check/push {MODEL_LOCAL} -> {model} ({MODEL_BYTES} bytes)\nstart: {srv}")
        print(f"adb forward tcp:{PORT} tcp:8080; {len(rows)} prompts -> /completion n_predict={N_PREDICT} temperature=0")
        return
    if not binary.is_file():
        sys.exit(f"missing {binary}: run build_llama_server.py first")
    out = ROOT / "ondevice" / "sms_spam" / f"out_{a.cell}"
    out.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%H:%M:%S")
    adb("shell", f"mkdir -p {bdir} {DEV}/models", check=True)
    adb("push", str(binary), f"{bdir}/llama-server", check=True)
    adb("shell", f"chmod 755 {bdir}/llama-server", check=True)
    have = adb("shell", f"stat -c %s {model} 2>/dev/null")
    if have != str(MODEL_BYTES):
        print(f"pushing model ({MODEL_BYTES} bytes; phone has {have or 'nothing'})...")
        adb("push", str(MODEL_LOCAL), model, check=True, timeout=7200)
    adb("shell", "pkill -f llama-serve[r]")
    adb("forward", f"tcp:{PORT}", "tcp:8080")
    stop = threading.Event()
    def keep_awake():  # a wake key every 20 s so the screen and CPU stay up while the server works
        while not stop.is_set():
            adb("shell", "input keyevent KEYCODE_WAKEUP")
            stop.wait(20)

    threading.Thread(target=keep_awake, daemon=True).start()
    try:
        adb("shell", srv, timeout=60)
        t0 = time.time()
        while True:
            try:
                if http("/health", timeout=5).get("status") == "ok":
                    break
            except Exception:
                pass
            if time.time() - t0 > 240:
                sys.exit("server not healthy after 240 s; see " + adb("shell", f"tail -20 /data/local/tmp/llama_server_{a.cell}.log"))
            time.sleep(3)
        print(f"server up after {time.time() - t0:.0f} s")
        first = http("/tokenize", {"content": rows[0]["prompt"]})["tokens"]
        assert first[0] == SPECIAL_FIRST_TOKEN, f"first token {first[0]} is not <|im_start|> ({SPECIAL_FIRST_TOKEN})"
        print(f"special-token check ok: first id {first[0]}, {len(first)} prompt tokens")
        from types import SimpleNamespace
        from eval.scorers import classification as scorer
        ex_all = json.loads(EVAL_SET.read_text())["examples"]
        outputs, t_run, right = {}, time.time(), 0
        with open(out / "outputs.jsonl", "w") as f:
            for n, r in enumerate(rows, 1):
                t_q = time.time()
                resp = http("/completion", {"prompt": r["prompt"], "n_predict": N_PREDICT, "temperature": 0.0, "top_k": 1,
                                            "stop": ["<|im_end|>"], "cache_prompt": False, "seed": 0})
                outputs[r["i"]] = resp["content"]
                pred = scorer.extract_predictions([resp["content"]], SimpleNamespace(all=ex_all, task="sms_spam"))[0]
                right += pred == r["gold"]
                print(f"[{n:2d}/{len(rows)}] gold={r['gold']:<4} pred={pred:<4} {'OK ' if pred == r['gold'] else 'MISS'} "
                      f"running {right}/{n} = {right / n:.0%}  out={resp['content'].strip()[:30]!r}  {time.time() - t_q:.1f}s", flush=True)
                f.write(json.dumps({"i": r["i"], "output": resp["content"], "tokens_evaluated": resp.get("tokens_evaluated"),
                                    "tokens_predicted": resp.get("tokens_predicted")}) + "\n")
        log = adb("shell", f"cat /data/local/tmp/llama_server_{a.cell}.log")
        (out / "server.log").write_text(log)
    finally:
        stop.set()
        adb("shell", "pkill -f llama-serve[r]")
        adb("forward", "--remove", f"tcp:{PORT}")
    res, preds = score(rows, outputs)
    res.update({"cell": a.cell, "ngl": ngl, "llama_cpp": "eadc418 (paper pin)", "model": MODEL_NAME, "sample": "25 spam + 25 ham, seed 20261029",
                "started": started, "finished": time.strftime("%H:%M:%S"), "run_seconds": round(time.time() - t_run),
                "server": server_log_facts(log)})
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def compare(a):
    from eval.scorers import classification as scorer
    from types import SimpleNamespace
    ex = json.loads(EVAL_SET.read_text())["examples"]
    rows = {r["i"]: r for r in map(json.loads, open(a.prompts))}
    es = SimpleNamespace(all=ex, task="sms_spam")
    ls = [{json.loads(l)["i"]: json.loads(l)["output"] for l in open(p)} for p in a.files]
    same_text = sum(ls[0][i] == ls[1][i] for i in rows)
    p0 = scorer.extract_predictions([ls[0][i] for i in rows], es)
    p1 = scorer.extract_predictions([ls[1][i] for i in rows], es)
    print(json.dumps({"n": len(rows), "identical_text": same_text, "same_label": sum(x == y for x, y in zip(p0, p1))}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--cell", choices=["cpu", "gpu"], required=True)
    r.add_argument("--prompts", default=str(PROMPTS))
    r.add_argument("--serial", default=SERIAL, help="adb serial (USB serial, or <phone-ip>:5555 over Wi-Fi); default $ONDEVICE_SERIAL")
    r.add_argument("--dry-run", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("files", nargs=2)
    c.add_argument("--prompts", default=str(PROMPTS))
    a = ap.parse_args()
    run(a) if a.cmd == "run" else compare(a)
