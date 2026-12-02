# Fig. 9a / M07: BC5CDR NER on a OnePlus 8 Pro, 'Paper-alert abstract index' (overnight job)

Model: Qwen3.5-0.8B, LoRA-merged, MNN 4-bit HQQ block 32, 8-bit lm_head (span F1 0.811) (evanlyhf/MobileAIFactory-BC5CDR-NER-Qwen3.5-0.8B-MNN-4bit-OnePlus8Pro); MNN 47ccf6c6bb5b, CPU x4, answer lengths: eos.
Phone: OnePlus IN2025 (SM8250), Android 13. Conditions: airplane mode already on (Wi-Fi kept on in it); screen panel; gate 28.0 C.
Requests: 300 measured in 1 batch(es); prompt tokens median 72.0 / p95 104.0; reference answer tokens median 19.5 / p95 67.0; decode forwards median 19.0. Requirement shape: {'prompt_tokens': 32, 'answer_tokens': 45, 'cached_prefix_tokens': 40}.

| Metric | Statistic | Measured | Requirement | Pass |
|---|---|--:|---|---|
| peak memory (MB) | max Pss over the run (dumpsys/smaps; PSS + GPU as in the profile) | 1177.3 | <= 5800 | PASS  |
| peak memory (MB) | max VmHWM (resident high-water mark; conservative) | 1233.1 | <= 5800 | PASS  |
| prefill (tokens/s) | median | 82.425 | >= 2.96 | PASS  |
| prefill (tokens/s) | p95 (slow tail: 95% of requests at least this fast = 5th percentile) | 61.722 | >= 2.96 | PASS  |
| decode (tokens/s) | median | 15.49 | >= 5 | PASS  |
| decode (tokens/s) | p95 (slow tail: 95% of requests at least this fast = 5th percentile) | 14.668 | >= 5 | PASS  |
| energy (J per request) | average over the batch, bm:current_now, net of pre-batch idle | 11.774 | <= 15.66 | PASS  |
| time to first token (s) | median | 0.863 | <= 10.8 | PASS  |
| time to first token (s) | p95 | 1.252 | <= 10.8 | PASS  |
| whole answer (s) | p95 | 6.046 | <= 21.6 | PASS  |

Prefill tokens/s: {'n': 300, 'min': 54.42, 'p05': 61.722, 'median': 82.425, 'mean': 80.681, 'p95': 92.631, 'max': 95.14}
Decode tokens/s: {'n': 300, 'min': 11.79, 'p05': 14.668, 'median': 15.49, 'mean': 15.392, 'p95': 15.79, 'max': 16.16}
Time to first token (s): {'n': 300, 'min': 0.576, 'p05': 0.793, 'median': 0.863, 'mean': 0.923, 'p95': 1.252, 'max': 1.958}
Whole request (s): {'n': 300, 'min': 0.64, 'p05': 0.866, 'median': 2.158, 'mean': 2.884, 'p95': 6.046, 'max': 35.167}
Energy per request (J): 11.774 net of pre-batch idle (bm:current_now); 11.746 net of post-batch idle; per-request indicative {'n': 300, 'min': 2.174, 'p05': 3.288, 'median': 8.427, 'mean': 11.659, 'p95': 24.896, 'max': 151.78}; gauge updates per request {'n': 300, 'min': 0.0, 'p05': 1.0, 'median': 2.0, 'mean': 2.797, 'p95': 6.0, 'max': 35.0}
Peak memory (MB = 10^6 B): Pss 1177.3, VmHWM 1233.1
Profile values for this configuration: {'peak_memory_mb': 550, 'prefill_tps': 167, 'decode_tps': 45.9, 'energy_j': 7.04, 'source': 'SCENARIOS.md M07, Qwen3.5-0.8B Q4 MNN CPU row (MNN default 4-bit export, 256-token prompt + 256-token answer, energy for 32 + 45 tokens)'}

- rep1: exit 0, 300 requests in 873.6 s (load 1.35 s), battery {'start': 22.6, 'end': 28.6, 'max': 28.6} C, level {'start': 100, 'end': 95}, CPU capped in 0/28 samples, max thermal status 0, suspended requests 0, powered False, gate {'passed': True, 'passed_by': 'limit', 'waited_s': 0.3, 'issues': None, 'battery_temp_c': 22.9}
