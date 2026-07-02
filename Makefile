-include .env

comma := ,

# ---------------------------------------------------------------------------
# Tooling
# ---------------------------------------------------------------------------

USE_UV_HF            ?= 1

# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------

TARGET_REPO          ?= protoLabsAI/Ornith-1.0-35B-FP8
DONOR_REPO           ?= Capicua25x/Ornith-1.0-35B-MXFP4-Vision-MTP
DONOR_MTP_FILE       ?= model-mtp.safetensors
OUT_MTP_FILE         ?= model-mtp.safetensors

MODEL_DIR_BASENAME 	 ?= Ornith-1.0-35B-FP8-E4M3-MTP
MODEL_DIR            ?= $(CURDIR)/$(MODEL_DIR_BASENAME)
OUT_DIR              ?= $(MODEL_DIR)
FORCE                ?= 0

# ---------------------------------------------------------------------------
# vLLM container
# ---------------------------------------------------------------------------

IMAGE                ?= vllm/vllm-openai:v0.23.0-ubuntu2404
CONTAINER            ?= ornith-35b-fp8-e4m3-mtp
API_KEY              ?= local-dev-key

GPU_NO               ?= 1
GPU_UUID             := $(shell nvidia-smi --query-gpu=gpu_uuid --format=csv,noheader,nounits -i $(GPU_NO))
GPU_DEVICE           ?= device=$(GPU_UUID)

HF_HOME              ?= /var/lib/docker/container_volumes/hf_models
VLLM_CACHE_ROOT      ?= $(HF_HOME)/vllm_cache
DATA_DIR             ?= /var/lib/docker/projects/sample_data

PORT                 ?= 8998
MODEL_CTR            ?= /models/$(MODEL_DIR_BASENAME)
# local model testing (use ${MODEL} without --model then): $(MODEL_CTR)
MODEL                ?= kyr0/Ornith-35B-FP8-E4M3-MTP
SERVED_NAME          ?= ornith-35b-fp8-e4m3-mtp

DTYPE                ?= auto
GPU_MEM_UTIL         ?= 0.70
KV_CACHE_BYTES       ?=
KV_CACHE_DTYPE       ?= fp8_e4m3
MAX_LEN              ?= 262144
MAX_SEQS             ?= 4
BATCH_TOKS           ?= 8192
SHM_SIZE             ?= 32g
TP                   ?= 1
SEED                 ?= 31337

SPEC_DECODE          ?= 1
SPEC_METHOD          ?= mtp
NUM_SPEC_TOKENS      ?= 2
SPEC_CONFIG          ?= {"method":"$(SPEC_METHOD)"$(comma)"num_speculative_tokens":$(NUM_SPEC_TOKENS)}

REASONING_PARSER     ?= qwen3
TOOL_CALL_PARSER     ?= qwen3_xml
DISABLE_LOG_REQUESTS ?= 0

MEMORY_FLAG          = $(if $(KV_CACHE_BYTES),--kv-cache-memory-bytes "$(KV_CACHE_BYTES)",--gpu-memory-utilization "$(GPU_MEM_UTIL)")
SPEC_FLAG            = $(if $(filter 1 true yes on,$(SPEC_DECODE)),--speculative-config '$(SPEC_CONFIG)',)
LOG_FLAG             = $(if $(filter 1 true yes on,$(DISABLE_LOG_REQUESTS)),--disable-log-requests,)

STRESS_REQS        	 	?= 32
STRESS_PARALLEL    	 	?= 4
STRESS_MAX_TOKENS    	?= 4096
STRESS_TEMP          	?= 0.6
STRESS_TOP_P         	?= 0.95
STRESS_TOP_K         	?= 20
STRESS_PROMPTS_FILE    	?=
STRESS_SHUFFLE_PROMPTS 	?= 1
STRESS_RANDOM_NONCE    	?= 1

.PHONY: help uv-login graft start stop restart logs log-once status test models shell clean start-h200 start-rtx6000-ada start-rtx6000-blackwell stress

help:
	@echo "Targets:"
	@echo "  make uv-login     Login to Hugging Face via uv-managed hf CLI"
	@echo "  make graft        Build ./Ornith-1.0-35B-FP8-E4M3-MTP from target + donor MTP"
	@echo "  make start        Serve with vLLM on GPU_NO=$(GPU_NO)"
	@echo "  make test         Smoke-test OpenAI-compatible endpoint"
	@echo "  make logs         Follow container logs"
	@echo "  make stop         Stop/remove container"
	@echo
	@echo "Important vars:"
	@echo "  TARGET_REPO=$(TARGET_REPO)"
	@echo "  DONOR_REPO=$(DONOR_REPO)"
	@echo "  DONOR_MTP_FILE=$(DONOR_MTP_FILE)"
	@echo "  OUT_MTP_FILE=$(OUT_MTP_FILE)"
	@echo "  MODEL_DIR=$(MODEL_DIR)"
	@echo "  GPU_NO=$(GPU_NO)"
	@echo "  GPU_UUID=$(GPU_UUID)"
	@echo "  PORT=$(PORT)"
	@echo "  MAX_LEN=$(MAX_LEN)"
	@echo "  SPEC_CONFIG=$(SPEC_CONFIG)"

uv-login:
	uv run hf auth login

graft:
	chmod +x ./graft.sh
	TARGET_REPO="$(TARGET_REPO)" \
	DONOR_REPO="$(DONOR_REPO)" \
	DONOR_MTP_FILE="$(DONOR_MTP_FILE)" \
	OUT_MTP_FILE="$(OUT_MTP_FILE)" \
	OUT_DIR="$(OUT_DIR)" \
	FORCE="$(FORCE)" \
	USE_UV_HF="$(USE_UV_HF)" \
	./graft.sh

start:
	@test -d "$(MODEL_DIR)" || (echo "Missing MODEL_DIR=$(MODEL_DIR). Run: make graft" >&2; exit 1)
	@test -f "$(MODEL_DIR)/$(OUT_MTP_FILE)" || (echo "Missing MTP sidecar: $(MODEL_DIR)/$(OUT_MTP_FILE). Run: make graft" >&2; exit 1)
	docker rm -f "$(CONTAINER)" >/dev/null 2>&1 || true
	docker run -d \
		--name "$(CONTAINER)" \
		--label "host.pwd=$$PWD" \
		--gpus '"$(GPU_DEVICE)"' \
		--ulimit memlock=-1 \
		--ulimit stack=67108864 \
		--restart unless-stopped \
		--ipc=host \
		--shm-size="$(SHM_SIZE)" \
		-p "$(PORT):8000" \
		-v "$(MODEL_DIR):$(MODEL_CTR):ro" \
		-v "$(HF_HOME):/root/.cache/huggingface" \
		-v "$(VLLM_CACHE_ROOT):/root/.cache/vllm" \
		-v "$(DATA_DIR):/data:ro" \
		-e "HF_HOME=/root/.cache/huggingface" \
		-e "VLLM_CACHE_ROOT=/root/.cache/vllm" \
		-e "CUDA_DEVICE_ORDER=PCI_BUS_ID" \
		"$(IMAGE)" \
			--model "$(MODEL)" \
			--host 0.0.0.0 \
			--port 8000 \
			--api-key "$(API_KEY)" \
			--served-model-name "$(SERVED_NAME)" \
			--trust-remote-code \
			--dtype "$(DTYPE)" \
			--tensor-parallel-size "$(TP)" \
			$(MEMORY_FLAG) \
			--kv-cache-dtype "$(KV_CACHE_DTYPE)" \
			--max-model-len "$(MAX_LEN)" \
			--max-num-seqs "$(MAX_SEQS)" \
			--max-num-batched-tokens "$(BATCH_TOKS)" \
			--seed "$(SEED)" \
			--reasoning-parser "$(REASONING_PARSER)" \
			--enable-auto-tool-choice \
			--tool-call-parser "$(TOOL_CALL_PARSER)" \
			$(SPEC_FLAG) \
			$(LOG_FLAG)
	@echo "Started: http://127.0.0.1:$(PORT)/v1"
	@echo "Container: $(CONTAINER)"

stop:
	docker rm -f "$(CONTAINER)" >/dev/null 2>&1 || true

restart: stop start

logs:
	docker logs -f "$(CONTAINER)"

log-once:
	docker logs --tail=200 "$(CONTAINER)"

status:
	@docker ps --filter "name=$(CONTAINER)" --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
	@curl -fsS "http://127.0.0.1:$(PORT)/v1/models" \
		-H "Authorization: Bearer $(API_KEY)" | jq . || true

models:
	curl -sS "http://127.0.0.1:$(PORT)/v1/models" \
		-H "Authorization: Bearer $(API_KEY)" | jq .

test:
	curl -sS "http://127.0.0.1:$(PORT)/v1/chat/completions" \
		-H "Authorization: Bearer $(API_KEY)" \
		-H "Content-Type: application/json" \
		-d '{ \
			"model": "$(SERVED_NAME)", \
			"messages": [ \
				{"role": "user", "content": "Return JSON only: {\"ok\":true,\"model\":\"ornith\"}"} \
			], \
			"temperature": 0.2, \
			"max_tokens": 128 \
		}' | jq .

shell:
	docker exec -it "$(CONTAINER)" bash

clean:
	rm -rf "$(OUT_DIR)"

start-h200:
	$(MAKE) start GPU_NO=$(GPU_NO) MAX_LEN=262144 MAX_SEQS=4 BATCH_TOKS=8192 GPU_MEM_UTIL=0.90 NUM_SPEC_TOKENS=2

start-rtx6000-ada:
	$(MAKE) start GPU_NO=$(GPU_NO) MAX_LEN=32768 MAX_SEQS=1 BATCH_TOKS=4096 GPU_MEM_UTIL=0.88 NUM_SPEC_TOKENS=1

start-rtx6000-blackwell:
	$(MAKE) start GPU_NO=$(GPU_NO) MAX_LEN=131072 MAX_SEQS=2 BATCH_TOKS=8192 GPU_MEM_UTIL=0.90 NUM_SPEC_TOKENS=2

stress:
	chmod +x ./stress.sh
	PORT="$(PORT)" \
	API_KEY="$(API_KEY)" \
	SERVED_NAME="$(SERVED_NAME)" \
	REQS="$(STRESS_REQS)" \
	PARALLEL="$(STRESS_PARALLEL)" \
	MAX_TOKENS="$(STRESS_MAX_TOKENS)" \
	TEMP="$(STRESS_TEMP)" \
	TOP_P="$(STRESS_TOP_P)" \
	TOP_K="$(STRESS_TOP_K)" \
	PROMPTS_FILE="$(STRESS_PROMPTS_FILE)" \
	SHUFFLE_PROMPTS="$(STRESS_SHUFFLE_PROMPTS)" \
	RANDOM_NONCE="$(STRESS_RANDOM_NONCE)" \
	./stress.sh

watch-mtp:
	docker logs -f "$(CONTAINER)" 2>&1 | grep --line-buffered -E \
		"SpecDecoding metrics|Avg prompt throughput|Avg generation throughput|GPU KV cache|Accepted throughput|Drafted throughput|Avg Draft acceptance rate"

metrics:
	curl -sS "http://127.0.0.1:$(PORT)/metrics"

stress-watch:
	( $(MAKE) watch-mtp & echo $$! > /tmp/ornith-watch-mtp.pid )
	sleep 2
	$(MAKE) stress
	sleep 5
	-kill $$(cat /tmp/ornith-watch-mtp.pid) 2>/dev/null || true