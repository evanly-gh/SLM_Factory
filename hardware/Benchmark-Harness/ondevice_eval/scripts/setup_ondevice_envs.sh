#!/usr/bin/env bash
# Build the two Python environments the on-device accuracy scorers need, on a laptop (needs `uv`).
#   .venv_errant : ERRANT + pinned spaCy model, for the gec_bea19 scorer   (point ERRANT_VENV at it)
#   .venv_rouge  : rouge_score, for the dialogsum scorer                   (run ondevice_task.py with its python)
# Versions match the environments the published results were scored with.
# scripts/setup_metric_envs.sh is the factory's Hyak-only version of the ERRANT step (hardcoded cluster paths).
#
#   bash scripts/setup_ondevice_envs.sh [TARGET_DIR]      # default: the ondevice_eval folder
set -euo pipefail
command -v uv >/dev/null || { echo "uv is required: https://docs.astral.sh/uv/" >&2; exit 1; }
TARGET="${1:-$(cd "$(dirname "$0")/.." && pwd)}"
SPACY_MODEL_WHEEL="https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"

if ! "$TARGET/.venv_errant/bin/python" -c 'import errant' >/dev/null 2>&1; then
  rm -rf "$TARGET/.venv_errant"
  uv venv --python 3.11 "$TARGET/.venv_errant"
  uv pip install --python "$TARGET/.venv_errant/bin/python" "errant==3.0.2" "spacy<4" "$SPACY_MODEL_WHEEL"
fi
if ! "$TARGET/.venv_rouge/bin/python" -c 'import rouge_score' >/dev/null 2>&1; then
  rm -rf "$TARGET/.venv_rouge"
  uv venv --python 3.11 "$TARGET/.venv_rouge"
  uv pip install --python "$TARGET/.venv_rouge/bin/python" "rouge-score==0.1.2"
fi
"$TARGET/.venv_errant/bin/python" -c 'import errant, spacy; print("errant ok, spacy", spacy.__version__)'
"$TARGET/.venv_rouge/bin/python" -c 'import rouge_score; print("rouge_score ok")'
echo "ERRANT_VENV=$TARGET/.venv_errant   (run dialogsum with $TARGET/.venv_rouge/bin/python)"
