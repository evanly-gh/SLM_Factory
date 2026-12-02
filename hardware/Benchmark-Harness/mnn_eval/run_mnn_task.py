"""On-device accuracy of the ten MNN fine-tuned models (OnePlus 15, MNN Llm API, CPU or OpenCL), whole eval sets.

Counterpart of ../ondevice_eval/ondevice_task.py + run_full.py (llama.cpp). Per task: fetch the MNN folder from Hyak
(over the ssh ControlMaster), push the model + the on-phone driver (mnn_eval_driver) + prompts, run greedy with NO chat
template (the prompts are already rendered), pull outputs, score with the repo scorers, delete the model.

  python3 run_mnn_task.py run --task sms_spam --cell cpu [--limit 20]      # --limit: smoke test (results go to out_<cell>_smoke)
  python3 run_mnn_task.py run --task sms_spam --cell gpu
  python3 run_mnn_task.py score --task sms_spam --cell cpu                  # re-score saved outputs (no phone)
  python3 run_mnn_task.py run-all --cell cpu                                # all ten, resumable

Results: results/<task>/out_<cell>/{outputs.jsonl, driver.log, result.json, manifest.json}.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OND = ROOT.parent / "ondevice_eval"
sys.path.insert(0, str(OND))
import ondevice_task as o  # noqa: E402  (TASKS table, scorers, headline)

HYAK = os.environ.get("ONDEVICE_HYAK_ROOT", "/gscratch/<group>/<user>/SLM_Factory") + "/outputs/mnn"  # factory checkout on Hyak
SSH = ["ssh", "-T", "-o", f"ControlPath={Path.home()}/.ssh/cm-hyak", "-o", "ControlMaster=no", os.environ.get("ONDEVICE_SSH_TARGET", "user@klone.hyak.uw.edu")]  # set ONDEVICE_SSH_TARGET=<your login>@klone.hyak.uw.edu
# MNN runtimes (built by build_mnn.sh): pinned = the paper's commit, head = Phase 1's later commit, export = the version that exported the models
REFS = {"pinned": ("510ac8f15d10", "MNN 3.3.1 (510ac8f, paper-pinned)"), "head": ("a8ec49781e19", "MNN 3.6.1 (a8ec497, head)"),
        "export": ("47ccf6c6bb5b", "MNN 3.6.1 (47ccf6c, exporter version)")}


def build_dir(ref):
    return Path.home() / f"mnn_runtime/MNN-{REFS[ref][0]}/build_android"
DEV = "/data/local/tmp/mnn_eval"
SERIAL = os.environ.get("ONDEVICE_SERIAL", "")  # adb serial of the phone (adb devices)
STAGE = Path(os.environ.get("MNN_STAGE", Path.home() / "slm_mnn_stage"))
QDIR = {"calendar_json": "model-mnn-q4", "ner_bc5cdr": "model-mnn-q4", "sms_spam": "model-mnn-q4", "xlam_bfcl": "model-mnn-q4"}
ORDER = ["sms_spam", "ner_bc5cdr", "goemotions", "calendar_json", "dialogsum", "multiconer", "gec_bea19", "xlam_bfcl", "clinc150", "topv2"]


class LoadFailed(RuntimeError):
    """The MNN build cannot load the model (not a transient error)."""


def now():
    return time.strftime("%H:%M:%S")


def adb(*a, check=False, timeout=600):
    r = subprocess.run(["adb", "-s", SERIAL, *a], capture_output=True, text=True, timeout=timeout)
    if check and r.returncode:
        raise RuntimeError(f"adb {' '.join(a)}: {r.stderr.strip()[:300]}")
    return r.stdout


def qdir(task):
    return QDIR.get(task, "model-mnn-q8")


def res_dir(task, cell, smoke=False, ref="pinned"):
    d = ROOT / "results" / task / (f"out_{cell}_{ref}" + ("_smoke" if smoke else ""))
    d.mkdir(parents=True, exist_ok=True)
    return d


def fetch(task):
    """Model folder + manifest + prompts from Hyak into STAGE/<task>; skipped when already complete."""
    dst = STAGE / task
    marker = dst / ".complete"
    if marker.exists():
        return dst
    dst.mkdir(parents=True, exist_ok=True)
    print(f"[{now()}] fetching {task}/{qdir(task)} from Hyak", flush=True)
    cmd = f"cd {HYAK}/{task} && tar -cf - manifest.json prompts.jsonl {qdir(task)}"
    p1 = subprocess.Popen(SSH + [cmd], stdout=subprocess.PIPE)
    p2 = subprocess.run(["tar", "-xf", "-", "-C", str(dst)], stdin=p1.stdout)
    p1.stdout.close()
    if p1.wait() or p2.returncode:
        raise RuntimeError(f"fetch failed for {task}")
    marker.write_text(now())
    return dst


def push_runtime(ref):
    adb("shell", f"mkdir -p {DEV}/bin_{ref} {DEV}/models {DEV}/out", check=True)
    for f in ["mnn_eval_driver", "libMNN.so"]:
        src = build_dir(ref) / f
        if not src.exists():
            raise FileNotFoundError(src)
        adb("push", str(src), f"{DEV}/bin_{ref}/{f}", check=True)
    adb("shell", f"chmod 755 {DEV}/bin_{ref}/mnn_eval_driver", check=True)


def check_rows(task, prompts):
    """The MNN prompts' source rows must be the examples we score against (same eval set)."""
    t = o.T(task)
    ex = json.loads(t.eval_set.read_text())["examples"]
    bad = 0
    for i, p in enumerate(prompts):
        r = p["row"]
        if i >= len(ex) or ex[i].get("text") != r.get("text"):
            bad += 1
    return bad, len(ex)


def collect(task, cell, d, smoke):
    outs = {}
    f = d / "outputs.jsonl"
    for line in f.read_text().splitlines():
        r = json.loads(line)
        txt = r["output"]
        if txt.endswith("\n"):  # MNN's response() appends one "\n" (its default end_with) after the generated text
            txt = txt[:-1]
        for stop in ("<|im_end|>", "<|endoftext|>"):
            if txt.endswith(stop):
                txt = txt[: -len(stop)]
        outs[r["index"]] = (txt, r)
    return outs


def finish(task, cell, d, extra, ref="pinned"):
    t = o.T(task)
    prompts = [json.loads(l) for l in open(d / "prompts.jsonl")]
    examples = json.loads(t.eval_set.read_text())["examples"]
    outs = collect(task, cell, d, False)
    idx = sorted(outs)
    rows = [{"i": i, "src_i": i} for i in idx]
    outputs = {i: outs[i][0] for i in idx}
    try:
        res = {k: v for k, v in o.headline(t, rows, examples, outputs).items() if k != "failures"}
    except Exception as e:  # gec_bea19 / dialogsum need metric venvs: re-score later with `score`
        res = {"score_error": f"{type(e).__name__}: {str(e)[:200]}"}
    gen = [outs[i][1]["gen_tokens"] for i in idx]
    res.update(extra)
    res.update({"task": task, "cell": cell, "engine": REFS[ref][1], "mnn_ref": ref, "n": len(idx), "n_prompts": len(prompts),
                "gen_tokens_max": max(gen) if gen else None, "hit_max_new": sum(g >= extra.get("max_new", 10**9) for g in gen),
                "headline_metric": getattr(t.scorer, "METRIC", None)})
    (d / "result.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_class", "confusion")}, indent=1, default=str))


def run(a):
    task, cell, ref = a.task, a.cell, a.mnn
    smoke = a.limit > 0
    d = res_dir(task, cell, smoke, ref)
    stage = fetch(task)
    manifest = json.loads((stage / "manifest.json").read_text())
    rc = manifest["runtime_config"]
    prompts = [json.loads(l) for l in open(stage / "prompts.jsonl")]
    bad, n_ex = check_rows(task, prompts)
    print(f"[{now()}] {task}: {len(prompts)} prompts, eval set {n_ex}, row mismatches vs our eval set: {bad}", flush=True)
    if bad:
        sys.exit(f"{task}: MNN prompts do not match our eval examples ({bad} rows); scoring against them would be wrong")
    (d / "manifest.json").write_text((stage / "manifest.json").read_text())
    (d / "prompts.jsonl").write_text((stage / "prompts.jsonl").read_text())
    push_runtime(ref)
    adb("shell", "pkill -9 mnn_eval_driver; sleep 1")
    mdir = f"{DEV}/models/{task}"
    adb("shell", f"mkdir -p {mdir}")
    if not adb("shell", f"ls {mdir}/{qdir(task)}/llm.mnn.weight 2>&1").strip().endswith("llm.mnn.weight"):
        print(f"[{now()}] pushing model", flush=True)
        adb("push", str(stage / qdir(task)), mdir + "/", check=True, timeout=3600)
    adb("push", str(stage / "prompts.jsonl"), f"{mdir}/prompts.jsonl", check=True)
    out_dev = f"{DEV}/out/{task}_{cell}_{ref}{'_smoke' if smoke else ''}.jsonl"
    log_dev = out_dev.replace(".jsonl", ".log")
    backend = "cpu" if cell == "cpu" else "opencl"
    LDP = os.environ.get("MNN_LDP", ".")  # the phone's /vendor/lib64 on this path breaks linking (vendor libs cannot be mapped)
    started = now()
    t_run = time.time()
    n_total = a.limit or len(prompts)
    for attempt in range(1, 6):
        # the vendor library path must reach only the driver (exec'd inside sh): on nohup itself it breaks linking
        inner = (f"cd {DEV}/bin_{ref} && LD_LIBRARY_PATH={LDP} exec ./mnn_eval_driver --model_dir {mdir}/{qdir(task)} "
                 f"--prompts {mdir}/prompts.jsonl --out {out_dev} --backend {backend} --max_new {rc['max_new_tokens']} "
                 f"--max_all {rc['max_all_tokens']} {'--limit ' + str(a.limit) if a.limit else ''} "
                 f"{'--threads ' + str(a.threads) if a.threads else ''}")
        cmd = f"nohup sh -c '{inner}' >> {log_dev} 2>&1 &"
        print(f"[{now()}] launching driver (attempt {attempt}, backend={backend})", flush=True)
        adb("shell", cmd)
        time.sleep(20)
        while adb("shell", "pgrep -f mnn_eval_driver").strip():
            n = adb("shell", f"wc -l < {out_dev} 2>/dev/null").strip() or "0"
            print(f"[{now()}] {n}/{n_total}", flush=True)
            time.sleep(a.poll)
        n = int((adb("shell", f"wc -l < {out_dev} 2>/dev/null").strip() or "0"))
        log = adb("shell", f"cat {log_dev}")
        if "LOAD FAILED" in log:  # the runtime cannot load this model: retrying cannot help
            adb("pull", log_dev, str(d / "driver.log"))
            raise LoadFailed(f"{task}: MNN {ref} build failed to load the model: {log.strip().splitlines()[-3:]}")
        if n >= n_total and "DONE" in log:
            break
        print(f"[{now()}] driver stopped at {n}/{n_total}; log tail: {log[-300:]!r}", flush=True)
        time.sleep(30)
    adb("pull", out_dev, str(d / "outputs.jsonl"), check=True)
    adb("pull", log_dev, str(d / "driver.log"), check=True)
    if not a.keep_model:
        adb("shell", f"rm -rf {mdir}")
    facts = {"started": started, "finished": now(), "run_seconds": round(time.time() - t_run), "backend": backend,
             "max_new": rc["max_new_tokens"], "mnn_quant": manifest["mnn"]["artifact_dir"], "winner": manifest["winner"]["selector"],
             "manifest_gguf_score": manifest["winner"]["gguf_score"]}
    finish(task, cell, d, facts, ref)


def run_auto(a):
    """Paper procedure, as for llama.cpp: the paper-pinned MNN where it can load and run the model, else the head build."""
    if a.mnn != "auto":
        return run(a)
    try:
        return run(argparse.Namespace(**{**vars(a), "mnn": "pinned"}))
    except LoadFailed as e:
        print(f"[{now()}] {a.task}: pinned MNN cannot load the model ({e}); falling back to the head build", flush=True)
        return run(argparse.Namespace(**{**vars(a), "mnn": "head"}))


def rescore(a):
    ref = a.mnn if a.mnn != "auto" else "head"
    d = res_dir(a.task, a.cell, a.limit > 0, ref)
    old = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
    keep = {k: v for k, v in old.items() if k in ("started", "finished", "run_seconds", "backend", "max_new", "mnn_quant", "winner", "manifest_gguf_score")}
    finish(a.task, a.cell, d, {**keep, "rescored": now()}, ref)


def run_all(a):
    for name in a.tasks:
        print(f"\n===== {name} MNN {a.cell} start {now()} =====", flush=True)
        try:
            run_auto(argparse.Namespace(task=name, cell=a.cell, limit=0, threads=a.threads, poll=a.poll, keep_model=False, mnn=a.mnn))
        except Exception as e:
            print(f"[{now()}] FAILED {name}: {e}", flush=True)
        (STAGE / name / ".complete").unlink(missing_ok=True)
        subprocess.run(["rm", "-rf", str(STAGE / name / qdir(name))])
        print(f"===== {name} done {now()} =====", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "score", "run-all"])
    ap.add_argument("--task", choices=ORDER)
    ap.add_argument("--tasks", nargs="+", default=ORDER)
    ap.add_argument("--cell", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", default="")
    ap.add_argument("--poll", type=int, default=30)
    ap.add_argument("--mnn", choices=["auto", *REFS], default="auto", help="MNN runtime build; auto = paper-pinned, falling back to head when it cannot load the model")
    ap.add_argument("--keep-model", dest="keep_model", action="store_true")
    a = ap.parse_args()
    {"run": run_auto, "score": rescore, "run-all": run_all}[a.cmd](a)
