# Fig. 9a / M07: BC5CDR NER on a OnePlus 8 Pro, 'Paper-alert abstract index' (overnight job)

Model: Qwen3.5-0.8B, LoRA-merged, MNN 4-bit HQQ block 32, 8-bit lm_head (span F1 0.811) (evanlyhf/MobileAIFactory-BC5CDR-NER-Qwen3.5-0.8B-MNN-4bit-OnePlus8Pro); MNN 47ccf6c6bb5b, CPU x4, answer lengths: reference.
Phone: OnePlus IN2025 (SM8250), Android 13. Conditions: airplane mode already on (Wi-Fi kept on in it); screen panel; gate 28.0 C.
Requests: 900 measured in 3 batch(es); prompt tokens median 72.0 / p95 104.0; reference answer tokens median 19.5 / p95 67.0; decode forwards median 19.5. Requirement shape: {'prompt_tokens': 32, 'answer_tokens': 45, 'cached_prefix_tokens': 40}.

| Metric | Statistic | Measured | Requirement | Pass |
|---|---|--:|---|---|
| peak memory (MB) | max Pss over the run (dumpsys/smaps; PSS + GPU as in the profile) | 1174.8 | <= 5800 | PASS  |
| peak memory (MB) | max VmHWM (resident high-water mark; conservative) | 1233.2 | <= 5800 | PASS  |
| prefill (tokens/s) | median | 129.87 | >= 2.96 | PASS  |
| prefill (tokens/s) | p95 (slow tail: 95% of requests at least this fast = 5th percentile) | 112.879 | >= 2.96 | PASS  |
| decode (tokens/s) | median | 30.0 | >= 5 | PASS  |
| decode (tokens/s) | p95 (slow tail: 95% of requests at least this fast = 5th percentile) | 27.377 | >= 5 | PASS  |
| energy (J per request) | average over the batch, bm:current_now, net of pre-batch idle | 7.885 | <= 15.66 | PASS  |
| time to first token (s) | median | 0.559 | <= 10.8 | PASS  |
| time to first token (s) | p95 | 0.763 | <= 10.8 | PASS  |
| whole answer (s) | p95 | 3.008 | <= 21.6 | PASS  |

Prefill tokens/s: {'n': 900, 'min': 36.41, 'p05': 112.879, 'median': 129.87, 'mean': 129.165, 'p95': 147.781, 'max': 153.48}
Decode tokens/s: {'n': 900, 'min': 10.26, 'p05': 27.377, 'median': 30.0, 'mean': 29.648, 'p95': 30.64, 'max': 30.94}
Time to first token (s): {'n': 900, 'min': 0.382, 'p05': 0.388, 'median': 0.559, 'mean': 0.58, 'p95': 0.763, 'max': 1.675}
Whole request (s): {'n': 900, 'min': 0.415, 'p05': 0.422, 'median': 1.411, 'mean': 1.522, 'p95': 3.008, 'max': 7.694}
Energy per request (J): 7.885 net of pre-batch idle (bm:current_now); 8.366 net of post-batch idle; per-request indicative {'n': 900, 'min': 1.087, 'p05': 1.939, 'median': 6.864, 'mean': 7.767, 'p95': 16.74, 'max': 47.55}; gauge updates per request {'n': 900, 'min': 0.0, 'p05': 0.0, 'median': 1.0, 'mean': 1.416, 'p95': 3.0, 'max': 8.0}
Peak memory (MB = 10^6 B): Pss 1174.8, VmHWM 1233.2
Profile values for this configuration: {'peak_memory_mb': 550, 'prefill_tps': 167, 'decode_tps': 45.9, 'energy_j': 7.04, 'source': 'SCENARIOS.md M07, Qwen3.5-0.8B Q4 MNN CPU row (MNN default 4-bit export, 256-token prompt + 256-token answer, energy for 32 + 45 tokens)'}

- rep1: exit 0, 300 requests in 473.6 s (load 1.85 s), battery {'start': 23.1, 'end': 31.2, 'max': 31.1} C, level {'start': 100, 'end': 98}, CPU capped in 0/15 samples, max thermal status 3, suspended requests 0, powered False, gate {'passed': True, 'passed_by': 'limit', 'waited_s': 0.2, 'issues': None, 'battery_temp_c': 22.1}
- rep2: exit 0, 300 requests in 459.0 s (load 1.21 s), battery {'start': 26.6, 'end': 32.8, 'max': 32.7} C, level {'start': 96, 'end': 91}, CPU capped in 0/15 samples, max thermal status 3, suspended requests 0, powered False, gate {'passed': True, 'passed_by': 'limit', 'waited_s': 138.7, 'issues': None, 'battery_temp_c': 27.9}
- rep3: exit 0, 300 requests in 457.0 s (load 1.16 s), battery {'start': 27.2, 'end': 32.3, 'max': 32.2} C, level {'start': 89, 'end': 82}, CPU capped in 0/15 samples, max thermal status 3, suspended requests 0, powered False, gate {'passed': True, 'passed_by': 'limit', 'waited_s': 139.0, 'issues': None, 'battery_temp_c': 28.0}
