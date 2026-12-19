#!/usr/bin/env bash
set -euo pipefail

model=$1
topics=$2
top_k_flag=$3
batch_size=$4
output=$5
mkdir -p "$(dirname "$output")"
temp_output=$(mktemp "$(dirname "$output")/.qwen3-run.XXXXXX")
port=$(python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')
log_file=$(mktemp)

vllm serve "$model" --port "$port" --max-model-len 4096 --gpu-memory-utilization 0.85 >"$log_file" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; rm -f "$log_file" "$temp_output"' EXIT

ready=0
for ((attempt = 0; attempt < 450; attempt++)); do
    if python -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=1)' "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
        ready=1
        break
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
        cat "$log_file" >&2
        exit 1
    fi
    sleep 2
done
if ((ready == 0)); then
    cat "$log_file" >&2
    exit 1
fi

python src/rank_llm/scripts/run_rank_llm.py \
    --model_path="$model" "$top_k_flag" --dataset="$topics" \
    --retrieval_method=bm25 --base_url="http://127.0.0.1:$port/v1" \
    --pointwise_vllm \
    --prompt_template_path=src/rank_llm/rerank/prompt_templates/qwen3_reranker_template.yaml \
    --batch_size="$batch_size" --output_trec_file="$temp_output"

test -s "$temp_output"
awk 'NF != 6 || $5 < 0 || $5 > 1 {exit 1}' "$temp_output"
mv "$temp_output" "$output"
