#!/usr/bin/env bash
set -Eeuo pipefail

PORT="${PORT:-8998}"
API_KEY="${API_KEY:-local-dev-key}"
MODEL="${SERVED_NAME:-ornith-35b-fp8-mtp}"

REQS="${REQS:-32}"
PARALLEL="${PARALLEL:-4}"
MAX_TOKENS="${MAX_TOKENS:-1024}"
TEMP="${TEMP:-0.6}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-20}"

# Optional: one prompt per line.
PROMPTS_FILE="${PROMPTS_FILE:-}"

# Enabled by default. If PROMPTS_FILE is set, shuf picks one line per request.
SHUFFLE_PROMPTS="${SHUFFLE_PROMPTS:-1}"

# Enabled by default. Prevents prefix-cache / repeated-prefix pollution.
RANDOM_NONCE="${RANDOM_NONCE:-1}"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

need() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "missing command: $1" >&2
    exit 1
  }
}

need curl
need jq
need awk
need shuf

DEFAULT_PROMPTS_FILE="$TMP/default-prompts.txt"

cat > "$DEFAULT_PROMPTS_FILE" <<'EOF'
Explain speculative decoding for MoE transformer inference. Include implementation details, tradeoffs, and failure modes.
Write a Python implementation of a bounded async work queue with cancellation, backpressure, and metrics.
Design a vLLM deployment plan for a 35B MoE model on one H200. Discuss KV cache, FP8, batching, and failure modes.
Analyze why a draft model can produce low acceptance in speculative decoding. Include tokenizer, logits, quantization, and training mismatch.
Create a concise technical comparison of FP8, BF16, MXFP4, and NVFP4 inference for Hopper, Ada, and Blackwell GPUs.
Write a Makefile for serving a local Hugging Face model with Docker, selected GPU UUID, mounted cache volumes, and health checks.
Explain how to debug CUDA graph capture issues in a high-throughput inference server.
Draft a JSON schema for a model evaluation result with class labels, subclasses, confidence, rationale, and abstention handling.
Describe a robust architecture for multimodal document ingestion with OCR fallback, vector search, and provenance tracking.
Implement a TypeScript function that retries failed HTTP requests with exponential backoff, jitter, timeout, and abort support.
Explain how MoE expert routing interacts with quantization and why router layers are often kept in higher precision.
Write a detailed plan to benchmark OpenAI-compatible inference endpoints under concurrent load.
Debug a safetensors index mismatch in a grafted Hugging Face checkpoint.
Explain why SSM / linear-attention layers should usually stay BF16 during FP8 quantization.
Design a Prometheus metrics dashboard for vLLM speculative decoding.
Write a minimal Docker-based inference load-test harness using curl, jq, and xargs.
Explain CUDA graph warmup behavior in vLLM and how it impacts first-request latency.
Analyze the difference between accepted throughput, drafted throughput, and generation throughput.
Create a technical incident report for a model server where draft acceptance drops to zero.
Write a compact but robust Bash script that stress-tests an OpenAI-compatible endpoint.
EOF

if [[ -n "$PROMPTS_FILE" ]]; then
  [[ -f "$PROMPTS_FILE" ]] || {
    echo "PROMPTS_FILE does not exist: $PROMPTS_FILE" >&2
    exit 1
  }
  ACTIVE_PROMPTS_FILE="$PROMPTS_FILE"
else
  ACTIVE_PROMPTS_FILE="$DEFAULT_PROMPTS_FILE"
fi

PROMPT_COUNT="$(grep -cve '^[[:space:]]*$' "$ACTIVE_PROMPTS_FILE")"
[[ "$PROMPT_COUNT" -gt 0 ]] || {
  echo "no prompts found in $ACTIVE_PROMPTS_FILE" >&2
  exit 1
}

load_prompt() {
  local id="$1"

  if [[ "$SHUFFLE_PROMPTS" == "1" ]]; then
    grep -ve '^[[:space:]]*$' "$ACTIVE_PROMPTS_FILE" | shuf -n 1
  else
    grep -ve '^[[:space:]]*$' "$ACTIVE_PROMPTS_FILE" \
      | sed -n "$(( ((id - 1) % PROMPT_COUNT) + 1 ))p"
  fi
}

one_request() {
  local id="$1"
  local body out meta status time_total completion_tokens prompt_tokens total_tokens
  local prompt nonce

  prompt="$(load_prompt "$id")"

  if [[ "$RANDOM_NONCE" == "1" ]]; then
    nonce="$(date +%s%N)-${id}-${RANDOM}"
    prompt="nonce=${nonce}

${prompt}"
  else
    prompt="Request ${id}.

${prompt}"
  fi

  body="$(jq -nc \
    --arg model "$MODEL" \
    --arg prompt "$prompt" \
    --argjson max_tokens "$MAX_TOKENS" \
    --argjson temperature "$TEMP" \
    --argjson top_p "$TOP_P" \
    --argjson top_k "$TOP_K" \
    '{
      model: $model,
      messages: [
        {role: "user", content: $prompt}
      ],
      temperature: $temperature,
      top_p: $top_p,
      top_k: $top_k,
      max_tokens: $max_tokens
    }'
  )"

  out="$TMP/resp-$id.json"
  meta="$TMP/meta-$id.txt"

  curl -sS \
    -o "$out" \
    -w "%{http_code}\t%{time_total}\n" \
    "http://127.0.0.1:${PORT}/v1/chat/completions" \
    -H "Authorization: Bearer ${API_KEY}" \
    -H "Content-Type: application/json" \
    -d "$body" > "$meta" || true

  read -r status time_total < "$meta"

  prompt_tokens="$(jq -r '.usage.prompt_tokens // 0' "$out" 2>/dev/null || echo 0)"
  completion_tokens="$(jq -r '.usage.completion_tokens // 0' "$out" 2>/dev/null || echo 0)"
  total_tokens="$(jq -r '.usage.total_tokens // 0' "$out" 2>/dev/null || echo 0)"

  printf "%s\t%s\t%s\t%s\t%s\t%s\n" \
    "$id" "$status" "$time_total" "$prompt_tokens" "$completion_tokens" "$total_tokens" \
    > "$TMP/result-$id.tsv"
}

export -f one_request load_prompt
export PORT API_KEY MODEL MAX_TOKENS TEMP TOP_P TOP_K TMP
export ACTIVE_PROMPTS_FILE SHUFFLE_PROMPTS RANDOM_NONCE PROMPT_COUNT

echo "==> Stress test"
echo "    url=http://127.0.0.1:${PORT}/v1/chat/completions"
echo "    model=${MODEL}"
echo "    reqs=${REQS} parallel=${PARALLEL} max_tokens=${MAX_TOKENS}"
echo "    prompts=${ACTIVE_PROMPTS_FILE} count=${PROMPT_COUNT} shuffle=${SHUFFLE_PROMPTS} nonce=${RANDOM_NONCE}"

wall_start_ms="$(date +%s%3N)"

seq 1 "$REQS" | xargs -P "$PARALLEL" -I{} bash -c 'one_request "$@"' _ {}

wall_end_ms="$(date +%s%3N)"
wall_ms=$((wall_end_ms - wall_start_ms))

cat "$TMP"/result-*.tsv > "$TMP/results.tsv"

echo
echo "id status seconds prompt_tokens completion_tokens total_tokens"
if command -v column >/dev/null 2>&1; then
  column -t "$TMP/results.tsv"
else
  cat "$TMP/results.tsv"
fi

echo
awk -v wall_ms="$wall_ms" '
BEGIN {
  ok=0; fail=0; sum_sec=0; max_sec=0;
  prompt_tok=0; completion_tok=0; total_tok=0;
}
{
  if ($2 == 200) ok++; else fail++;
  sum_sec += $3;
  if ($3 > max_sec) max_sec = $3;
  prompt_tok += $4;
  completion_tok += $5;
  total_tok += $6;
}
END {
  n = ok + fail;
  wall_sec = wall_ms / 1000.0;

  printf "==> Summary\n";
  printf "ok=%d fail=%d\n", ok, fail;
  printf "wall_sec=%.3f\n", wall_sec;

  if (n > 0) {
    printf "avg_req_sec=%.3f max_req_sec=%.3f\n", sum_sec / n, max_sec;
  }

  printf "prompt_tokens=%d completion_tokens=%d total_tokens=%d\n", prompt_tok, completion_tok, total_tok;

  if (wall_sec > 0) {
    printf "completion_tok_per_sec=%.2f\n", completion_tok / wall_sec;
    printf "total_tok_per_sec=%.2f\n", total_tok / wall_sec;
  }
}
' "$TMP/results.tsv"