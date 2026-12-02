# Where `eval/`, `data/` and `agent/` came from

These three folders are a **subset copy** of the SLM Factory code (`github.com/evanly-gh/SLM_Factory`, `main`), taken from the Hyak working tree the models were trained and scored from. They hold only what the scorers need (68 files; the source folders have about 22 more).

**They do not match any single upstream commit exactly.** Compared with Evan's repo (checked 2026-11-18):

| Closest commit | Files identical (of 68) | Files that differ |
|---|---|---|
| `1af85ff` (2026-09-29, "model tier ablations, MNN Q4 -hqq flag activated") | 65 | `data/loaders/multiconer.py`, `data/loaders/address_bench.py`, `eval/scorers/address_gate.py` (these three equal the 2026-11-05 commits `fe1524a` / `08bc3d7`) |
| `fe1524a` / `08bc3d7` (2026-11-05, "address_bench task, filtered device pools…") | 64 | `agent/checkpoint.py`, `agent/graph.py`, `agent/data_rebuild.py`, `eval/scorers/ner.py` |

So the copy mixes September and November state, most likely the Hyak working tree with local edits. The scorers gave full-set CPU headline scores within 0.01 of the factory's own 1,000-row references on nine of the ten tasks; sms_spam differs by 0.016 (see the `result.json` files under `ondevice_full/`), but if you need the exact upstream scorer code, diff against the commits above rather than assuming either one.

`SOURCE_MANIFEST.txt` lists the git blob hash of every copied file, so any upstream checkout can be compared with `git hash-object <file>`.
