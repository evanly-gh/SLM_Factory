# On-device accuracy, 50-question seeded sample (OnePlus 15, llama-server)

| Task | Model | llama.cpp | Metric | CPU | GPU | CPU s | GPU s | 1000-row ref |
|---|---|---|---|---|---|---|---|---|
| clinc150 | ft-clinc150-model-q8_0.gguf | pinned | macro_f1 | 0.9167 | 0.9167 | 775 | 1397 | 0.9372 |
| goemotions | ft-goemotions-model-q8_0.gguf | pinned | ekman_macro_f1 | 0.7633 | 0.7633 | 77 | 194 | 0.5979 |
| multiconer | ft-multiconer-model-q8_0.gguf | pinned | micro_f1 | 0.6375 | 0.6375 | 267 | 307 | 0.6388 |
| topv2 | ft-topv2-model-q8_0.gguf | pinned | exact_match | 0.6562 | 0.6562 | 844 | 1308 | 0.599 |
| xlam_bfcl | ft-xlam-bfcl-model-q8_0.gguf | pinned | ast_arg_match | 0.8800 | 0.8800 | 693 | 883 | 0.874 |
| gec_bea19 | ft-gec-bea19-model-q8_0.gguf | pinned | errant_f05 | 0.4268 | 0.4400 | 473 | 506 | 0.5647 |
| dialogsum | ft-dialogsum-model-q8_0.gguf | pinned | rouge_l | 0.4933 | 0.4911 | 321 | 417 | 0.4817 |
| calendar_json | ft-calendar-json-model-q4_k_m.gguf | head | ast_arg_match | 0.8600 | 0.8600 | 220 | 184 | 0.8748 |
| ner_bc5cdr | ft-ner-bc5cdr-model-q4_k_m.gguf | head | span_f1 | 0.7778 | 0.7927 | 71 | 72 | 0.8532 |

sms_spam (done earlier, Qwen3-1.7B Q4_K_M, pinned, GPU partial offload): CPU 92% / GPU 94% accuracy on its own 25+25 sample, ref 0.9609.
clinc150 used n_ctx 2048 (spec 1024 is below its prompt length). calendar_json / ner_bc5cdr use llama.cpp head e09a78a.
