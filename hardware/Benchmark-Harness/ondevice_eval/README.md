# On-device accuracy evaluation of the ten fine-tuned models (llama.cpp, OnePlus 15)

Runs each task's fine-tuned GGUF through `llama-server` on the phone, sends the task's eval questions over adb port-forwarding, and scores the answers with the factory's own scorers. This measures **accuracy**, not speed or energy (that is `../paper_table5`). Results: the per-task `result.json` files under `ondevice_full/` (CPU and GPU). The summary write-ups (`ondevice_full_eval_results.md`, `ondevice_full_eval_gpu_vs_cpu.md`) are generated locally under the git-ignored `hardware/docs/` and are not distributed.

Tasks: clinc150, sms_spam, calendar_json, xlam_bfcl, ner_bc5cdr, goemotions, gec_bea19, multiconer, dialogsum, topv2.

## Layout

| Path | What |
|---|---|
| `ondevice_task.py` | One task: `prepare` (render prompts), `run` (push model, start server, query, score), `score` (re-score saved outputs). Holds the `TASKS` table (Hyak GGUF path, n_ctx, n_predict, scorer). |
| `run_full.py` | Driver: whole eval set for all ten tasks on `--cell cpu` or `--cell gpu`; fetches each GGUF, runs, deletes the model. Resumable. |
| `build_llama_server.py` | Cross-compiles the Android `llama-server` binaries (pinned `eadc418` and head, CPU and OpenCL) into `../paper_table5/third_party/out/`, using Phase 1's pinned build settings. |
| `build_llama_9c2e.py`, `run_9c2e_rerun.sh` | Build llama.cpp `9c2e0e4` (the Phase 1 head pin) into `../paper_table5/third_party/out_9c2e0e4/head` and re-run the head-build cells (ner_bc5cdr, calendar_json CPU and GPU; sms_spam GPU) with `FULL_DIRNAME=ondevice_full_9c2e0e4 LLAMA_OUT=out_9c2e0e4/head`. Results in `ondevice_full_9c2e0e4/`, logs in `logs/`; the first head runs used `e09a78a` and are in `ondevice_full/`. |
| `ondevice_llama_eval.py`, `ondevice_sms_spam.py` | The original sms_spam-only on-device pass that `ondevice_task.py` generalises. |
| `run_all.py` | Earlier 50-question driver; its `fetch()` (GGUF over the Hyak ssh ControlMaster) is reused by `run_full.py`. |
| `eval/`, `data/`, `agent/` | Copies of the SLM_Factory code the scorers import (scorers, metrics, eval-set loaders). Source: the Hyak working tree the models were scored from; it matches no single upstream commit exactly, see [PROVENANCE.md](PROVENANCE.md) and `SOURCE_MANIFEST.txt` (per-file hashes). `agent/` is needed only because `eval/judge_client.py` imports it (dialogsum). |
| `eval_sets/<run>/eval_set.json` | **Not distributed** (git-ignored: the repository does not ship datasets, they stay under their own licenses). The frozen held-out eval set of each task's factory run, one per task (run name in `TASKS`). Copy `<run>/artifacts/eval_set.json` from each factory run directory (`logs/runs/`) here, or point `ONDEVICE_EVAL_SETS` at a folder of `<run>/eval_set.json`. `ondevice_task.py prepare` renders them into the git-ignored `prompts*.jsonl`. |
| `scripts/setup_ondevice_envs.sh` | Builds `.venv_errant` (ERRANT, gec_bea19) and `.venv_rouge` (`rouge_score`, dialogsum) locally with `uv`; tested: the rebuilt venvs reproduce the gec_bea19 and dialogsum scores exactly. The venvs are not committed. |
| `scripts/setup_metric_envs.sh` | The factory's original ERRANT setup; Hyak-only (hardcoded cluster paths), kept for reference. |
| `ondevice_full/<task>/` | Full-set results: `sample_full.json` (seeded row indices), `out_cpu/` and `out_gpu/` (`outputs.jsonl`, `result.json`, `server.log`). |
| `ondevice/<task>/` | Earlier 50-question seeded-sample results (CPU and GPU) and `ondevice/summary.md`. |
| `logs_driver/` | stdout of the driver runs: task start/finish times, retries. |

## Needs outside this folder
- `llama-server` binaries in `../paper_table5/third_party/out/{pinned,head}/llama_{cpu,gpu}_server/` (untracked). Build them with `build_llama_server.py` in this folder (`--ref pinned|head`, `--targets cpu gpu`); it reuses `../paper_table5/build_binaries.py` and so needs Phase 1's build environment (NDK, CMake, the pinned and head llama.cpp checkouts).
- The fine-tuned GGUFs on Hyak (`<hyak-scratch>/SLM_Factory/artifacts/gguf/...`, path per task in `TASKS`); fetched through an ssh ControlMaster at `~/.ssh/cm-hyak`.
- `adb` and the phone (serial from `$ONDEVICE_SERIAL` or `--serial`), plugged in and unlocked; OpenCL from the phone's `/vendor/lib64` for GPU runs.
- Python venvs, built by `bash scripts/setup_ondevice_envs.sh`: `.venv_errant` for ERRANT (set `ERRANT_VENV` to it for gec_bea19) and `.venv_rouge` for `rouge_score` (run `ondevice_task.py` with its interpreter when scoring dialogsum).

## Method
ChatML prompt (`<|im_start|>user ... <|im_end|>\n<|im_start|>assistant\n`; hybrid Qwen3/Qwen3.5 students get an empty `<think>\n\n</think>\n\n`), `/completion` with greedy decoding (temperature 0, top_k 1, seed 0), `cache_prompt` off, stop `<|im_end|>`, `n_predict`/`n_ctx` from the task spec (clinc150 uses 2048, xlam_bfcl 4096 to fit every prompt). Server: `-ngl 0` (CPU) or `-ngl 99` (GPU), `--parallel 1 --no-warmup --cache-ram 0`.
Build: pinned llama.cpp `eadc418` where it runs the model and fully offloads it; head (upstream master) for the Qwen3.5 tasks (calendar_json, ner_bc5cdr) and for sms_spam on GPU (Q4_K_M only partly offloads on pinned).

## Run
```bash
cd Benchmark-Harness/ondevice_eval
python3 ondevice_task.py prepare --task clinc150 --full
python3 -u run_full.py --cell gpu --tasks clinc150          # all ten if --tasks is omitted
python3 ondevice_task.py score --task clinc150 --cell gpu --full   # re-score saved outputs (no phone needed)
```
`--dry-run` on `ondevice_task.py run` prints the adb pushes and the server command without touching the phone.

## Caveats
Run times in `result.json` are not performance numbers (uncontrolled phone state; the ner_bc5cdr GPU run includes a Mac sleep). Offload evidence is in `server.log` for the pinned builds only; the head build's log does not print it.
