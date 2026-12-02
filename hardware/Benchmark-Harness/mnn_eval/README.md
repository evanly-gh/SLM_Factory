# MNN on-device accuracy evaluation

On-device accuracy of the ten MNN-exported fine-tuned models on the OnePlus 15, through MNN's `Llm` API on CPU and on the OpenCL GPU, over the whole eval sets. This is the MNN counterpart of [`../ondevice_eval/`](../ondevice_eval/) (llama.cpp). It reuses that folder's `TASKS` table, prompt rendering and scorers (`import ondevice_task`).

**Results:** the per-task `results/<task>/out_*/result.json` files (MNN score per task and backend). The write-up with deltas against the MNN fine-tuned baseline (`mnn_ondevice_eval_results.md`) is generated locally under the git-ignored `hardware/docs/` and is not distributed.

## Files

| Path | What it is |
|---|---|
| `run_mnn_task.py` | Per-task driver: fetch the MNN model folder from Hyak, push the model, the on-phone driver and the prompts, run greedy decoding with no chat template (the prompts are already rendered), pull the outputs, score them, delete the model. `run`, `score` and `run-all` sub-commands. |
| `mnn_eval_driver.cpp` | The on-phone program (an executable `mnn_eval_driver` built alongside MNN's LLM engine): reads `prompts.jsonl`, generates, writes `outputs.jsonl`. |
| `build_mnn.sh` | Builds MNN for Android arm64 (LLM engine and OpenCL on) at a given commit and adds `mnn_eval_driver`. Source goes to `~/mnn_runtime/MNN-<commit>`. |
| `results/<task>/out_{cpu,gpu}_head/` | Final results: `result.json`, `outputs.jsonl`, `manifest.json`, `driver.log`. `prompts.jsonl` is git-ignored (large; `run_mnn_task.py` regenerates it). |
| `results/<task>/out_cpu_pinned_smoke/` | Smoke runs on the paper-pinned MNN that failed to load the models (log only). |
| `logs_driver/` | Runtime build and load-test logs. |

## Which MNN build

Two builds were tried, with the same flags:

- `pinned`: MNN `510ac8f` (3.3.1), the paper's commit. It **cannot load** the exported models (it asks for `embeddings_bf16.bin`, which the 3.6.1 exporter does not write). Only the smoke logs remain.
- `head`: MNN `a8ec497` (3.6.1), Phase 1's later commit. It loads all ten models on CPU and OpenCL, so **every reported result is `head`**. (`export` = `47ccf6c`, the exporter's version, gave identical outputs on 20 sms_spam rows.)

## Running

Needs `adb` and the phone, an ssh ControlMaster to Hyak (`~/.ssh/cm-hyak`), Phase 1's `third_party/src/mnn-fetch` MNN clone, and the Android NDK.

```bash
cd Benchmark-Harness/mnn_eval
bash build_mnn.sh a8ec49781e19 head                          # once
python3 run_mnn_task.py run --task sms_spam --cell cpu --limit 20   # smoke test (writes out_<cell>_smoke)
python3 run_mnn_task.py run-all --cell gpu                   # all ten tasks, resumable
python3 run_mnn_task.py score --task sms_spam --cell cpu     # re-score saved outputs, no phone
```

`--mnn auto|pinned|head|export` picks the runtime (auto = pinned first, head when pinned cannot load). Phone serial: `ONDEVICE_SERIAL` or the default in the script.

## Notes

- Resume is by row index, so re-running with a smaller `--limit` appends to the old output file.
- The model's `response()` appends one trailing newline, which scoring strips.
- Never put `/vendor/lib64` in `LD_LIBRARY_PATH` on the phone (linking breaks).
- The `manifest_gguf_score` field in each `result.json` is the factory's llama.cpp/GGUF reference, not the MNN baseline.
- Four tasks (multiconer, calendar_json, ner_bc5cdr, xlam_bfcl) are different training runs, and the last three smaller models, than the GGUFs in `ondevice_eval/`, so MNN and llama.cpp scores for them are not like-for-like.
- Timings are not performance numbers.
