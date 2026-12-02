# Fig. 9b / H09: DialogSum on a Galaxy S23, 'Dialer call summary' (feature inside an app)

Model: Qwen3-0.6B, LoRA-merged, MNN 8-bit block 64 (ROUGE-L 0.469) (evanlyhf/MobileAIFactory-DialogSum-Qwen3-0.6B-MNN-8bit-GalaxyS23); MNN 47ccf6c6bb5b, CPU x4, answer lengths: eos.
Phone: samsung SM-S911U (SM8550), Android 16. Conditions: airplane mode already on (Wi-Fi kept on in it); screen auto; gate 28.0 C.
Requests: 300 measured in 1 batch(es); prompt tokens median 219.0 / p95 413.15; reference answer tokens median 26.0 / p95 48.0; decode forwards median 29.0. Requirement shape: {'prompt_tokens': 175, 'answer_tokens': 40, 'cached_prefix_tokens': 30}.

| Metric | Statistic | Measured | Requirement | Pass |
|---|---|--:|---|---|
| peak memory (MB) | max Pss over the run (dumpsys/smaps; PSS + GPU as in the profile) | 1241.0 | <= 1024 | **FAIL**  |
| peak memory (MB) | max VmHWM (resident high-water mark; conservative) | 1422.8 | <= 1024 | **FAIL**  |
| prefill (tokens/s) | median | 370.18 | >= 350 | PASS  |
| prefill (tokens/s) | p95 (slow tail: 95% of requests at least this fast = 5th percentile) | 339.151 | >= 350 | **FAIL**  |
| decode (tokens/s) | median | 57.26 | >= 5 | PASS  |
| decode (tokens/s) | p95 (slow tail: 95% of requests at least this fast = 5th percentile) | 53.935 | >= 5 | PASS  |
| energy (J per request) | average over the batch, perfetto:current, net of pre-batch idle | 8.985 | <= 90 | PASS  |
| time to first token (s) | median | 0.595 | <= 0.5 | **FAIL**  |
| time to first token (s) | p95 | 1.13 | <= 0.5 | **FAIL**  |

Prefill tokens/s: {'n': 300, 'min': 300.02, 'p05': 339.151, 'median': 370.18, 'mean': 372.583, 'p95': 414.772, 'max': 473.06}
Decode tokens/s: {'n': 300, 'min': 43.89, 'p05': 53.935, 'median': 57.26, 'mean': 57.229, 'p95': 60.662, 'max': 61.49}
Time to first token (s): {'n': 300, 'min': 0.221, 'p05': 0.328, 'median': 0.595, 'mean': 0.643, 'p95': 1.13, 'max': 3.685}
Whole request (s): {'n': 300, 'min': 0.502, 'p05': 0.607, 'median': 1.108, 'mean': 1.206, 'p95': 2.047, 'max': 5.621}
Energy per request (J): 8.985 net of pre-batch idle (perfetto:current); 9.035 net of post-batch idle; per-request indicative {'n': 300, 'min': 3.319, 'p05': 4.035, 'median': 7.958, 'mean': 8.816, 'p95': 15.476, 'max': 40.973}; gauge updates per request {'n': 300, 'min': 2.0, 'p05': 3.0, 'median': 6.0, 'mean': 6.283, 'p95': 11.0, 'max': 32.0}
Peak memory (MB = 10^6 B): Pss 1241.0, VmHWM 1422.8
Profile values for this configuration: {'peak_memory_mb': 856, 'prefill_tps': 368, 'decode_tps': 49.8, 'energy_j': 10.4, 'source': 'SCENARIOS.md H09 / galaxys23_h09.json, Qwen3-0.6B Q8 MNN CPU (MNN default 8-bit export, 256 + 256 tokens, energy for 175 + 40 tokens)'}

- rep1: exit 0, 300 requests in 367.3 s (load 0.9 s), battery {'start': 21.2, 'end': 36.3, 'max': 36.1} C, level {'start': 100, 'end': 95}, CPU capped in 3/12 samples, max thermal status 0, suspended requests 0, powered False, gate {'passed': True, 'passed_by': 'limit', 'waited_s': 0.4, 'issues': None, 'battery_temp_c': 21.5}
