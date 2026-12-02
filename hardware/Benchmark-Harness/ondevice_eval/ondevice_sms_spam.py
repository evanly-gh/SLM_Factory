"""sms_spam on-device eval helper: render the exact prompts, then score raw model outputs.

  python3 ondevice_sms_spam.py prepare            -> ondevice/sms_spam/prompts.jsonl (nothing touches a phone)
  python3 ondevice_sms_spam.py score OUTPUTS.jsonl -> minority_f1 etc., using the repo's own scorer

Prompt text and scoring are the repo's (eval/scorers/classification.py). Only the Qwen3 hybrid ChatML wrapper is copied
from training/slm_helpers.py::_qwen_no_think_prompt, because importing slm_helpers pulls in torch.
The GGUF is the Qwen3-1.7B (hybrid) student, so the assistant turn is pre-filled with an empty think block.
"""
import json
import sys
import os
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent

# frozen eval sets (dataset rows; not distributed): <run>/eval_set.json from each factory run directory
EVAL_SETS = Path(os.environ.get("ONDEVICE_EVAL_SETS", ROOT / "eval_sets"))
sys.path.insert(0, str(ROOT))

from eval.scorers import classification as scorer  # noqa: E402

EVAL_SET = EVAL_SETS / "slm-sms-spam-ablation-nostop-l40s-40105478/eval_set.json"
OUT_DIR = ROOT / "ondevice/sms_spam"
MAX_NEW_TOKENS = 50   # tasks/sms_spam.py max_new_tokens
N_CTX = 1024          # tasks/sms_spam.py max_seq_length
STOP = ["<|im_end|>"]


def load_eval_set():
    d = json.loads(EVAL_SET.read_text())
    return SimpleNamespace(all=d["examples"], task=d["task"])


def qwen3_hybrid_prompt(prompt: str) -> str:
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def prepare():
    es = load_eval_set()
    prompts = scorer.build_prompts(es)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "prompts.jsonl", "w") as f:
        for i, (p, ex) in enumerate(zip(prompts, es.all)):
            f.write(json.dumps({"i": i, "prompt": qwen3_hybrid_prompt(p), "gold": ex["label"]}) + "\n")
    print(f"wrote {len(prompts)} prompts -> {OUT_DIR / 'prompts.jsonl'}")
    print(f"n_predict={MAX_NEW_TOKENS} n_ctx={N_CTX} stop={STOP} temperature=0")


def score(path):
    es = load_eval_set()
    rows = [json.loads(l) for l in open(path)]
    rows.sort(key=lambda r: r["i"])
    assert [r["i"] for r in rows] == list(range(len(es.all))), "outputs must cover every row exactly once"
    raw = [r["output"] for r in rows]
    preds = scorer.extract_predictions(raw, es)
    res = scorer.score_minority_f1(es, preds)
    print(json.dumps({k: v for k, v in res.items() if k != "failures"}, indent=1, default=str)[:1500])
    return res


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "score":
        score(sys.argv[2])
