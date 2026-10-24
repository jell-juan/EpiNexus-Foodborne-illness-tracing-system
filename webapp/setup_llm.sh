#!/usr/bin/env bash
# Installs the chat LLM for EpiNexus on a Mac: llama-cpp-python (Metal GPU) + Qwen2.5-Instruct GGUF.
# Run from the repo root with the venv active:   bash webapp/setup_llm.sh        (3B, ~2 GB)
#                                                 bash webapp/setup_llm.sh 1.5b   (faster, ~1 GB)
set -euo pipefail
SIZE="${1:-3b}"
case "$SIZE" in
  3b)   REPO_ID="Qwen/Qwen2.5-3B-Instruct-GGUF";   FILE="qwen2.5-3b-instruct-q4_k_m.gguf" ;;
  1.5b) REPO_ID="Qwen/Qwen2.5-1.5B-Instruct-GGUF"; FILE="qwen2.5-1.5b-instruct-q4_k_m.gguf" ;;
  *) echo "Use 3b or 1.5b"; exit 1 ;;
esac

if [ -z "${VIRTUAL_ENV:-}" ]; then echo "Activate the venv first: source .venv/bin/activate"; exit 1; fi
xcode-select -p >/dev/null 2>&1 || { echo "Install Xcode command line tools first: xcode-select --install"; exit 1; }

echo "==> Installing llama-cpp-python with Metal (compiles once, takes a few minutes)"
python -m pip install --upgrade pip wheel cmake >/dev/null
CMAKE_ARGS="-DGGML_METAL=on" python -m pip install --no-cache-dir llama-cpp-python
python -m pip install "huggingface_hub>=0.20"

echo "==> Downloading $FILE"
mkdir -p models
python - "$REPO_ID" "$FILE" <<'PY'
import sys
from huggingface_hub import hf_hub_download
print(hf_hub_download(repo_id=sys.argv[1], filename=sys.argv[2], local_dir="models"))
PY

echo "==> Quick test"
python - "models/$FILE" <<'PY'
import sys, time
from llama_cpp import Llama
t = time.time()
llm = Llama(model_path=sys.argv[1], n_ctx=1024, n_gpu_layers=-1, verbose=False)
out = llm.create_chat_completion(messages=[{"role": "user", "content": "Reply with the word ready."}], max_tokens=8)
print("Model says:", out["choices"][0]["message"]["content"].strip(), f"({time.time()-t:.1f}s)")
PY

echo
if [ "$SIZE" = "3b" ]; then
  echo "Done. Start the app:  python webapp/app.py"
else
  echo "Done. Start the app:  EPINEXUS_LLM_MODEL=models/$FILE python webapp/app.py"
fi
