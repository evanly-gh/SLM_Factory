# Fig. 9b / H09: DialogSum on a Galaxy S23, 'Dialer call summary' (feature inside an app)

Model: Qwen3-0.6B, LoRA-merged, MNN 8-bit block 64 (ROUGE-L 0.469) (evanlyhf/MobileAIFactory-DialogSum-Qwen3-0.6B-MNN-8bit-GalaxyS23); MNN 47ccf6c6bb5b, CPU x4, answer lengths: reference.
Phone: samsung SM-S911U (SM8550), Android 16. Conditions: airplane mode already on (Wi-Fi kept on in it); screen auto; gate 28.0 C.
Requests: 900 measured in 3 batch(es); prompt tokens median 219.0 / p95 413.15; reference answer tokens median 26.0 / p95 48.0; decode forwards median 26.0. Requirement shape: {'prompt_tokens': 175, 'answer_tokens': 40, 'cached_prefix_tokens': 30}.

| Metric | Statistic | Measured | Requirement | Pass |
|---|---|--:|---|---|
| peak memory (MB) | max Pss over the run (dumpsys/smaps; PSS + GPU as in the profile) | 1241.3 | <= 1024 | **FAIL**  |
| peak memory (MB) | max VmHWM (resident high-water mark; conservative) | 1423.2 | <= 1024 | **FAIL**  |
| prefill (tokens/s) | median | 370.35 | >= 350 | PASS  |
| prefill (tokens/s) | p95 (slow tail: 95% of requests at least this fast = 5th percentile) | 336.207 | >= 350 | **FAIL**  |
| decode (tokens/s) | median | 56.79 | >= 5 | PASS  |
| decode (tokens/s) | p95 (slow tail: 95% of requests at least this fast = 5th percentile) | 53.579 | >= 5 | PASS  |
| energy (J per request) | average over the batch, perfetto:current, net of pre-batch idle | 8.273 | <= 90 | PASS  |
| time to first token (s) | median | 0.596 | <= 0.5 | **FAIL**  |
| time to first token (s) | p95 | 1.141 | <= 0.5 | **FAIL**  |

Prefill tokens/s: {'n': 900, 'min': 229.7, 'p05': 336.207, 'median': 370.35, 'mean': 370.432, 'p95': 408.382, 'max': 461.41}
Decode tokens/s: {'n': 900, 'min': 43.44, 'p05': 53.579, 'median': 56.79, 'mean': 57.027, 'p95': 60.731, 'max': 62.25}
Time to first token (s): {'n': 900, 'min': 0.222, 'p05': 0.33, 'median': 0.596, 'mean': 0.647, 'p95': 1.141, 'max': 3.783}
Whole request (s): {'n': 900, 'min': 0.492, 'p05': 0.597, 'median': 1.048, 'mean': 1.148, 'p95': 1.945, 'max': 6.059}
Energy per request (J): 8.273 net of pre-batch idle (perfetto:current); 8.264 net of post-batch idle; per-request indicative {'n': 900, 'min': 2.993, 'p05': 3.956, 'median': 7.422, 'mean': 8.116, 'p95': 13.664, 'max': 45.682}; gauge updates per request {'n': 900, 'min': 2.0, 'p05': 3.0, 'median': 5.0, 'mean': 5.96, 'p95': 11.0, 'max': 34.0}
Peak memory (MB = 10^6 B): Pss 1241.3, VmHWM 1423.2
Profile values for this configuration: {'peak_memory_mb': 856, 'prefill_tps': 368, 'decode_tps': 49.8, 'energy_j': 10.4, 'source': 'SCENARIOS.md H09 / galaxys23_h09.json, Qwen3-0.6B Q8 MNN CPU (MNN default 8-bit export, 256 + 256 tokens, energy for 175 + 40 tokens)'}

- rep1: exit 0, 300 requests in 348.2 s (load 0.43 s), battery {'start': 21.6, 'end': 36.6, 'max': 36.2} C, level {'start': 100, 'end': 95}, CPU capped in 4/11 samples, max thermal status 0, suspended requests 0, powered False, gate {'passed': True, 'passed_by': 'limit', 'waited_s': 0.4, 'issues': None, 'battery_temp_c': 21.9}
- rep2: exit 0, 300 requests in 354.2 s (load 0.81 s), battery {'start': 25.8, 'end': 37.1, 'max': 37.1} C, level {'start': 95, 'end': 88}, CPU capped in 6/12 samples, max thermal status 0, suspended requests 0, powered False, gate {'passed': True, 'passed_by': 'limit', 'waited_s': 108.6, 'issues': None, 'battery_temp_c': 27.2}
- rep3: exit 0, 300 requests in 347.1 s (load 0.56 s), battery {'start': 25.9, 'end': 36.9, 'max': 36.9} C, level {'start': 87, 'end': 81}, CPU capped in 6/11 samples, max thermal status 0, suspended requests 0, powered False, gate {'passed': True, 'passed_by': 'limit', 'waited_s': 124.1, 'issues': None, 'battery_temp_c': 27.3}
