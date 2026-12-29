#!/usr/bin/env bash
# Generate the RULER benchmark of the paper: 13 synthetic tasks, 500 examples each, 4,096 tokens per example (prompt and answer together),
# with NVIDIA's generator at a fixed commit, the base-model template, the default seed of the generator (42)
# and the tokenizer of the evaluated model.
#
# usage: benchmarks/ruler.sh MODEL OUT_DIR [WORK_DIR]
#   MODEL     Hugging Face name whose tokenizer measures the lengths, for example tomg-group-umd/huginn-0125
#   OUT_DIR   receives OUT_DIR/<task>/validation.jsonl for the 13 tasks; give it to accuracy.py as --data-dir
#   WORK_DIR  checkout of the generator and its downloads (default: OUT_DIR/../ruler_code)
# Set PYTHON to choose the interpreter (default python3).
# Needs git, curl, wget and network access to GitHub, huggingface.co and the sites of the text sources.
# The generator draws its needles from the packages pinned below, so their versions matter.
set -euo pipefail

MODEL=${1:?usage: ruler.sh MODEL OUT_DIR [WORK_DIR]}
OUT=$(realpath -m "${2:?usage: ruler.sh MODEL OUT_DIR [WORK_DIR]}")
WORK=$(realpath -m "${3:-$OUT/../ruler_code}")
PYTHON=${PYTHON:-python3}

COMMIT=db43f92ff634bbce1c33d1fb15858aec4bba509a
WORDS_SHA256=affcd6d45fdf3cc843d585c99c97ad615094e760e6c4756b654bab6c73bc2eca
PINNED="wonderwords==3.0.1 nltk==3.10.4 tenacity==9.2.1 html2text==2025.4.15 beautifulsoup4==4.15.0"
TASKS="niah_single_1 niah_single_2 niah_single_3 niah_multikey_1 niah_multikey_2 niah_multikey_3 niah_multivalue niah_multiquery vt cwe fwe qa_1 qa_2"

# the tokenizer revisions of the paper
case "$MODEL" in
  tomg-group-umd/huginn-0125) REVISION=bb6621b65e90b6a4b9b29ef88dc83866d450470c ;;
  smcleish/Recurrent-Llama-3.2-train-recurrence-32) REVISION=a5f6f126e9d9302445346844f1d7d29d111a06eb ;;
  *) REVISION=main; echo "warning: no pinned tokenizer revision for $MODEL, using main" >&2 ;;
esac

mkdir -p "$WORK/bin" "$OUT"
# prepare.py starts its generators with the command `python`, so that command has to be the interpreter that has the packages
printf '#!/bin/sh\nexec "%s" "$@"\n' "$(command -v "$PYTHON")" > "$WORK/bin/python"
chmod +x "$WORK/bin/python"
export PATH="$WORK/bin:$PATH"
export PYTHONPATH="$WORK/pydeps${PYTHONPATH:+:$PYTHONPATH}"
if ! "$PYTHON" -c 'import sys; from importlib.metadata import version
for p in sys.argv[1:]:
    name, wanted = p.split("==")
    assert version(name) == wanted, p' $PINNED 2>/dev/null; then
  "$PYTHON" -m pip install --quiet --target "$WORK/pydeps" $PINNED pyyaml tqdm scipy
fi

TOKENIZER=$("$PYTHON" -c 'import sys; from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], revision=sys.argv[2], allow_patterns=["*.json", "*.py"]))' "$MODEL" "$REVISION")

if [ ! -d "$WORK/RULER" ]; then
  git clone --quiet https://github.com/NVIDIA/RULER.git "$WORK/RULER"
fi
git -C "$WORK/RULER" checkout --quiet "$COMMIT"

JSON="$WORK/RULER/scripts/data/synthetic/json"
if head -c 40 "$JSON/english_words.json" | grep -q "git-lfs"; then  # the word list is a Git LFS file
  curl -sSL -o "$JSON/english_words.json" "https://media.githubusercontent.com/media/NVIDIA/RULER/$COMMIT/scripts/data/synthetic/json/english_words.json"
fi
echo "$WORDS_SHA256  $JSON/english_words.json" | sha256sum --check --quiet
(
  cd "$JSON"
  [ -s PaulGrahamEssays.json ] || "$PYTHON" download_paulgraham_essay.py
  [ -s squad.json ] && [ -s hotpotqa.json ] || bash download_qa_dataset.sh
)

cd "$WORK/RULER/scripts"
# With the Huginn tokenizer one question of qa_2 only fits in 4,096 tokens with its own 10 documents.
# The generator steps down by 10 documents from 25, lands on 5, which cannot hold the question, and retries without end.
# The patch stops the step at 10.
git checkout --quiet "$COMMIT" -- data/synthetic/qa.py
"$PYTHON" - data/synthetic/qa.py <<'PY'
import sys
text = open(sys.argv[1]).read()
old = "                if used_docs > incremental:\n                    used_docs -= incremental\n"
assert old in text
open(sys.argv[1], "w").write(text.replace(old, "                used_docs = max(incremental, used_docs - incremental)\n"))
PY
for task in $TASKS; do
  "$PYTHON" data/prepare.py --save_dir "$OUT" --benchmark synthetic --task "$task" --tokenizer_path "$TOKENIZER" --tokenizer_type hf \
    --max_seq_length 4096 --model_template_type base --num_samples 500
done
for task in $TASKS; do  # prepare.py does not stop when a generator fails
  [ "$(wc -l < "$OUT/$task/validation.jsonl")" -eq 500 ] || { echo "$task: generation failed" >&2; exit 1; }
done
echo "13 tasks of 500 examples in $OUT"
