"""On-device accuracy pass for any of the ten tasks' fine-tuned GGUFs, through llama-server on the phone.

Same method as the sms_spam pass (ondevice_llama_eval.py): the Mac renders the repo's prompts, wraps them in ChatML
(empty think block for the hybrid Qwen3 / Qwen3.5 students, none for Qwen3-4B-Instruct-2507), sends them to
/completion with greedy decoding, stop <|im_end|>, no prompt cache, and scores with the repo's own scorer.

  python3 ondevice_task.py prepare --task clinc150            # render 50-question seeded sample, nothing touches the phone
  python3 ondevice_task.py run --task clinc150 --cell cpu     # -ngl 0
  python3 ondevice_task.py run --task clinc150 --cell gpu     # -ngl 99 (OpenCL, pinned eadc418; Q8_0 is fully supported)
  python3 ondevice_task.py score --task clinc150 --cell cpu   # re-score saved outputs (used for gec_bea19 / dialogsum)

Qwen3.5-2B tasks (calendar_json, ner_bc5cdr) need --ref head: the pinned build cannot load that architecture.
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent

# frozen eval sets (dataset rows; not distributed): <run>/eval_set.json from each factory run directory
EVAL_SETS = Path(os.environ.get("ONDEVICE_EVAL_SETS", ROOT / "eval_sets"))
PT5 = ROOT.parent / "paper_table5"  # Benchmark-Harness/paper_table5: third_party/out/<ref>/llama_<cell>_server/llama-server
sys.path.insert(0, str(ROOT))

SERIAL = os.environ.get("ONDEVICE_SERIAL", "")  # or pass --serial
DEV = "/data/local/tmp/paper_bench"
PORT, SEED, N_SAMPLE = 8080, 20261029, 50
FULL = "--full" in sys.argv  # whole eval set, CPU only, results under ondevice_full/; an interrupted run resumes from its outputs.jsonl
PROMPTS, SAMPLE = ("prompts_full.jsonl", "sample_full.json") if FULL else ("prompts_50.jsonl", "sample_50.json")
SPECIAL_FIRST_TOKEN = 151644  # <|im_start|> in the Qwen3 / Qwen3.5 vocabulary
I4, H17, H35 = "Qwen_Qwen3-4B-Instruct-2507", "Qwen_Qwen3-1.7B", "Qwen_Qwen3.5-2B"

# run dir, gguf, bytes, base (instruct = no think block), scorer module, score fn, n_predict, n_ctx  (n_predict / n_ctx = task spec)
TASKS = {
    "clinc150": ("slm-clinc150-ablation-nostop-l40s-40105479", f"{I4}/aad0f37c32af/model-q8_0.gguf", 4280403232, "instruct", "classification", "score_macro_f1", 50, 2048),
    "goemotions": ("slm-goemotions-ckpt-39708679", f"{I4}/49e25682b820/model-q8_0.gguf", 4280403232, "instruct", "multilabel_emotion", "score", 128, 1024),
    "multiconer": ("slm-multiconer-l40s-39881531", f"{I4}/0d31c43dce1b/model-q8_0.gguf", 4280403232, "instruct", "fine_ner", "score", 512, 2048),
    "topv2": ("slm-topv2-l40s-39969102", f"{I4}/b910f63e168f/model-q8_0.gguf", 4280403232, "instruct", "semantic_parse", "score", 512, 2048),
    "xlam_bfcl": ("slm-xlam-bfcl-l40s-39361648", f"{I4}/d9ff84dfc0cf/model-q8_0.gguf", 4280403232, "instruct", "function_call", "score", 256, 4096),
    "gec_bea19": ("slm-gec-bea19-l40s-39881529", f"{I4}/c8161591ac91/model-q8_0.gguf", 4280403232, "instruct", "gec", "score", 256, 1024),
    "dialogsum": ("slm-dialogsum-l40s-39969104", f"{I4}/ed8b65d5f67b/model-q8_0.gguf", 4280403232, "instruct", "summarization", "score", 512, 2048),
    "sms_spam": ("slm-sms-spam-ablation-nostop-l40s-40105478", f"{H17}/8447f32451ff/model-q4_k_m.gguf", 1282438912, "hybrid", "classification", "score_minority_f1", 50, 1024),
    "calendar_json": ("slm-calendar-json-l40s-39294409", f"{H35}/1335a9ae7c9b/model-q4_k_m.gguf", None, "hybrid", "function_call", "score", 256, 2048),
    "ner_bc5cdr": ("slm-ner-bc5cdr-l40s-39311801", f"{H35}/d7f5e62b1c40/model-q4_k_m.gguf", None, "hybrid", "ner", "score", 512, 2048),
}


class T:
    def __init__(self, name):
        (self.run_dir, self.gguf, self.bytes, self.base, self.scorer_name, self.score_fn,
         self.n_predict, self.n_ctx) = TASKS[name]
        self.name = name
        self.eval_set = EVAL_SETS / self.run_dir / "eval_set.json"
        self.gguf_local = ROOT / "artifacts/gguf" / self.gguf
        self.model_name = f"ft-{name.replace('_', '-')}-{Path(self.gguf).name}"
        self.out_dir = ROOT / (os.environ.get("FULL_DIRNAME", "ondevice_full") if FULL else "ondevice") / name
        self.scorer = __import__(f"eval.scorers.{self.scorer_name}", fromlist=["x"])

    def wrap(self, p):
        pre = f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n"
        return pre if self.base == "instruct" else pre + "<think>\n\n</think>\n\n"

    def es(self, rows, examples):
        return SimpleNamespace(all=[examples[r["src_i"]] for r in rows], task=self.name)


def adb(*a, check=False, timeout=600):
    r = subprocess.run(["adb", "-s", SERIAL, *a], capture_output=True, text=True, timeout=timeout)
    if check and r.returncode:
        sys.exit(f"adb {' '.join(a)} failed: {r.stderr.strip()[-300:]}")
    return r.stdout.strip()


def kill_servers():
    """SIGKILL every llama-server and wait until none is left: a SIGTERM'd GPU server can linger and still hold port 8080."""
    for _ in range(15):
        if adb("shell", "pkill -9 llama-server; sleep 1; ps -A | grep -c llama-serve[r]").strip() in ("0", ""):
            return
    sys.exit("llama-server would not die")


def http(path, payload=None, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=None if payload is None else json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def prepare(t):
    ex = json.loads(t.eval_set.read_text())["examples"]
    idx = list(range(len(ex))) if FULL else sorted(random.Random(SEED).sample(range(len(ex)), N_SAMPLE))
    full = t.scorer.build_prompts(SimpleNamespace(all=ex, task=t.name))
    rows = [{"i": n, "src_i": s, "prompt": t.wrap(full[s])} for n, s in enumerate(idx)]
    t.out_dir.mkdir(parents=True, exist_ok=True)
    (t.out_dir / PROMPTS).write_text("".join(json.dumps(r) + "\n" for r in rows))
    (t.out_dir / SAMPLE).write_text(json.dumps({"seed": SEED, "n_pool": len(ex), "src_idx": idx}))
    print(f"{t.name}: {len(rows)} prompts from a pool of {len(ex)} (seed {SEED}) -> {t.out_dir / PROMPTS}")
    print(f"n_predict={t.n_predict} n_ctx={t.n_ctx} base={t.base} scorer={t.scorer_name}.{t.score_fn}")


def headline(t, rows, examples, outputs):
    """The task's own score on the given rows; the repo scorers return the headline as `f1`."""
    preds = t.scorer.extract_predictions([outputs[r["i"]] for r in rows], t.es(rows, examples))
    return getattr(t.scorer, t.score_fn)(t.es(rows, examples), preds)


def server_facts(log):
    f = {k: (m.group(0) if (m := re.search(p, log)) else None) for k, p in
         {"offloaded": r"offloaded (\d+)/(\d+) layers", "graph_splits": r"graph splits = (\d+)",
          "build": r"build: (\d+ \([0-9a-f]+\))", "n_ctx": r"n_ctx\s*=\s*(\d+)"}.items()}
    f["opencl_device"] = next((l.strip() for l in log.splitlines() if "ggml_opencl" in l and "device" in l.lower()), None)
    return f


def finish(t, a, rows, examples, outputs, extra):
    try:
        res = {k: v for k, v in headline(t, rows, examples, outputs).items() if k != "failures"}
    except Exception as e:  # gec_bea19 / dialogsum need their metric venvs; outputs are saved, re-score later with `score`
        res = {"score_error": f"{type(e).__name__}: {str(e)[:200]}"}
    res.update(extra)
    res.update({"task": t.name, "cell": a.cell, "llama_cpp": a.ref, "model": t.model_name, "n": len(rows),
                "sample": "full eval set" if FULL else f"50 random, seed {SEED}", "headline_metric": getattr(t.scorer, "METRIC", None)})
    (t.out_dir / f"out_{a.cell}" / "result.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_class", "confusion")}, indent=1, default=str))


def run(a):
    global SERIAL
    SERIAL = a.serial
    t = T(a.task)
    ngl = 0 if a.cell == "cpu" else 99
    bdir = f"{DEV}/{a.ref}/llama_{a.cell}_server"
    binary = PT5 / "third_party" / (os.environ.get("LLAMA_OUT") or f"out/{a.ref}") / f"llama_{a.cell}_server" / "llama-server"
    model = f"{DEV}/models/{t.model_name}"
    rows = [json.loads(l) for l in open(t.out_dir / PROMPTS)]
    examples = json.loads(t.eval_set.read_text())["examples"]
    srv = (f"setsid sh -c 'cd {bdir} && exec env LD_LIBRARY_PATH=.:/vendor/lib64 ./llama-server -m {model} --host 127.0.0.1 "
           f"--port 8080 -c {t.n_ctx} -ngl {ngl} --parallel 1 --no-warmup --cache-ram 0 > /data/local/tmp/llama_server_{a.cell}.log 2>&1' "
           f"< /dev/null > /dev/null 2>&1 &")
    if a.dry_run:
        print(f"push {binary} -> {bdir}/\npush {t.gguf_local} -> {model}\nstart: {srv}")
        return
    if not binary.is_file():
        sys.exit(f"missing {binary}")
    out = t.out_dir / f"out_{a.cell}"
    out.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%H:%M:%S")
    adb("shell", f"mkdir -p {bdir} {DEV}/models", check=True)
    adb("push", str(binary), f"{bdir}/llama-server", check=True)
    adb("shell", f"chmod 755 {bdir}/llama-server", check=True)
    want = str(t.gguf_local.stat().st_size)
    if adb("shell", f"stat -c %s {model} 2>/dev/null") != want:
        print(f"pushing model ({want} bytes)...", flush=True)
        adb("push", str(t.gguf_local), model, check=True, timeout=7200)
    kill_servers()
    adb("forward", f"tcp:{PORT}", "tcp:8080")
    stop = threading.Event()

    def keep_awake():
        while not stop.is_set():
            adb("shell", "input keyevent KEYCODE_WAKEUP")
            stop.wait(20)

    threading.Thread(target=keep_awake, daemon=True).start()
    outputs, t_run, log = {}, time.time(), ""
    try:
        adb("shell", srv, timeout=60)
        t0 = time.time()
        while True:
            try:
                if http("/health", timeout=5).get("status") == "ok":
                    break
            except Exception:
                pass
            if time.time() - t0 > 600:
                sys.exit("server not healthy after 600 s; " + adb("shell", f"tail -20 /data/local/tmp/llama_server_{a.cell}.log"))
            time.sleep(3)
        print(f"server up after {time.time() - t0:.0f} s", flush=True)
        toks = [len(http("/tokenize", {"content": r["prompt"]})["tokens"]) for r in rows]
        first = http("/tokenize", {"content": rows[0]["prompt"]})["tokens"][0]
        marker = http("/tokenize", {"content": "<|im_start|>", "parse_special": True})["tokens"]  # id differs per vocab (Qwen3 151644, Qwen3.5 248045)
        assert marker == [first], f"first token {first} is not the single <|im_start|> token {marker}"
        over = [n for n, k in enumerate(toks) if k > t.n_ctx - t.n_predict]
        print(f"special-token check ok; prompt tokens min/max {min(toks)}/{max(toks)}; over budget {len(over)}", flush=True)
        if over:
            sys.exit(f"{len(over)} prompts exceed n_ctx {t.n_ctx} - n_predict {t.n_predict}; raise the context for {t.name}")
        part, n_ok = [], 0
        done = {}
        if FULL and (out / "outputs.jsonl").exists():  # resume an interrupted full run
            for l in open(out / "outputs.jsonl"):
                d = json.loads(l)
                done[d["i"]] = d
            print(f"resuming: {len(done)} rows already done", flush=True)
        with open(out / "outputs.jsonl", "a" if done else "w") as f:
            for n, r in enumerate(rows, 1):
                if r["i"] in done:
                    outputs[r["i"]] = done[r["i"]]["output"]
                    part.append(r)
                    continue
                t_q = time.time()
                resp = http("/completion", {"prompt": r["prompt"], "n_predict": t.n_predict, "temperature": 0.0, "top_k": 1,
                                            "stop": ["<|im_end|>"], "cache_prompt": False, "seed": 0})
                outputs[r["i"]] = resp["content"]
                part.append(r)
                run_s = "running n/a"
                if not FULL or n % 100 == 0:
                    try:  # running headline on the rows finished so far (not available for scorers that shell out)
                        run_s = f"running {headline(t, part, examples, outputs).get('f1'):.3f}"
                    except Exception:
                        pass
                print(f"[{n:2d}/{len(rows)}] {run_s}  gen={resp.get('tokens_predicted')}tok  out={resp['content'].strip()[:60]!r}  {time.time() - t_q:.1f}s", flush=True)
                f.write(json.dumps({"i": r["i"], "output": resp["content"], "tokens_evaluated": resp.get("tokens_evaluated"),
                                    "tokens_predicted": resp.get("tokens_predicted")}) + "\n")
                f.flush()
        log = adb("shell", f"cat /data/local/tmp/llama_server_{a.cell}.log")
        (out / "server.log").write_text(log)
    finally:
        stop.set()
        kill_servers()
        adb("forward", "--remove", f"tcp:{PORT}")
    finish(t, a, rows, examples, outputs, {"ngl": ngl, "started": started, "finished": time.strftime("%H:%M:%S"),
                                           "run_seconds": round(time.time() - t_run), "prompt_tokens_max": max(toks),
                                           "over_budget": len(over), "server": server_facts(log)})


def rescore(a):
    t = T(a.task)
    rows = [json.loads(l) for l in open(t.out_dir / PROMPTS)]
    examples = json.loads(t.eval_set.read_text())["examples"]
    outputs = {json.loads(l)["i"]: json.loads(l)["output"] for l in open(t.out_dir / f"out_{a.cell}" / "outputs.jsonl")}
    old = out_dir_result = t.out_dir / f"out_{a.cell}" / "result.json"
    keep = {k: v for k, v in json.loads(old.read_text()).items() if k in ("ngl", "started", "finished", "run_seconds", "prompt_tokens_max", "over_budget", "server")} if old.exists() else {}
    finish(t, a, rows, examples, outputs, {**keep, "rescored": time.strftime("%H:%M:%S")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "run", "score"])
    ap.add_argument("--task", choices=list(TASKS), required=True)
    ap.add_argument("--cell", choices=["cpu", "gpu"])
    ap.add_argument("--ref", choices=["pinned", "head"], default="pinned")
    ap.add_argument("--serial", default=SERIAL)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    {"prepare": lambda: prepare(T(a.task)), "run": lambda: run(a), "score": lambda: rescore(a)}[a.cmd]()
