#!/usr/bin/env bash
set -Eeuo pipefail

# Build an Ornith FP8 + MTP sidecar repo layout.
#
# Requirements:
#   - uv, unless USE_UV_HF=0 and a global hf CLI is available
#   - HF token already configured if required:
#       uv run hf auth login
#
# Usage:
#   chmod +x graft.sh
#   ./graft.sh

TARGET_REPO="${TARGET_REPO:-protoLabsAI/Ornith-1.0-35B-FP8}"
DONOR_REPO="${DONOR_REPO:-Capicua25x/Ornith-1.0-35B-MXFP4-Vision-MTP}"

CACHE_DIR="${CACHE_DIR:-./.hf-graft-cache}"
TARGET_DIR="${TARGET_DIR:-${CACHE_DIR}/target}"
DONOR_DIR="${DONOR_DIR:-${CACHE_DIR}/donor}"

OUT_DIR="${OUT_DIR:-./Ornith-1.0-35B-FP8-E4M3-MTP}"
DONOR_MTP_FILE="${DONOR_MTP_FILE:-model-mtp.safetensors}"
OUT_MTP_FILE="${OUT_MTP_FILE:-model-mtp.safetensors}"

FORCE="${FORCE:-0}"
USE_UV_HF="${USE_UV_HF:-1}"
UV_BIN="${UV_BIN:-uv}"
HF_BIN="${HF_BIN:-hf}"

die() {
  echo "ERROR: $*" >&2
  exit 1
}

need() {
  command -v "$1" >/dev/null 2>&1 || die "missing command: $1"
}

ensure_uv() {
  if command -v "$UV_BIN" >/dev/null 2>&1; then
    return 0
  fi

  echo "==> uv not found; installing uv into user environment"
  if command -v curl >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  elif command -v wget >/dev/null 2>&1; then
    wget -qO- https://astral.sh/uv/install.sh | sh
  else
    die "missing uv and missing curl/wget to install it"
  fi

  export PATH="$HOME/.local/bin:$PATH"
  command -v "$UV_BIN" >/dev/null 2>&1 || die "uv install failed or not in PATH"
}

hf() {
  if [[ "$USE_UV_HF" == "1" ]]; then
    "$UV_BIN" run hf "$@"
  else
    "$HF_BIN" "$@"
  fi
}

py() {
  "$UV_BIN" run python "$@"
}

link_or_copy() {
  local src="$1"
  local dst="$2"

  mkdir -p "$(dirname "$dst")"
  if ln "$src" "$dst" 2>/dev/null; then
    return 0
  fi
  cp -a "$src" "$dst"
}

download_target() {
  echo "==> Downloading target trunk: ${TARGET_REPO}"
  mkdir -p "$TARGET_DIR"

  hf download "$TARGET_REPO" \
    --repo-type model \
    --local-dir "$TARGET_DIR"
}

download_donor() {
  echo "==> Downloading donor MTP sidecar: ${DONOR_REPO}/${DONOR_MTP_FILE}"
  mkdir -p "$DONOR_DIR"

  hf download "$DONOR_REPO" \
    "$DONOR_MTP_FILE" \
    "config.json" \
    "model.safetensors.index.json" \
    --repo-type model \
    --local-dir "$DONOR_DIR" || {
      echo "Retrying with only ${DONOR_MTP_FILE} + config.json"
      hf download "$DONOR_REPO" \
        "$DONOR_MTP_FILE" \
        "config.json" \
        --repo-type model \
        --local-dir "$DONOR_DIR"
    }
}

prepare_out() {
  if [[ -e "$OUT_DIR" ]]; then
    [[ "$FORCE" == "1" ]] || die "OUT_DIR exists: ${OUT_DIR} ; rerun with FORCE=1"
    rm -rf "$OUT_DIR"
  fi
  mkdir -p "$OUT_DIR"
}

copy_target_repo() {
  echo "==> Materializing output repo: ${OUT_DIR}"

  shopt -s dotglob nullglob
  for src in "$TARGET_DIR"/*; do
    local base
    base="$(basename "$src")"

    [[ "$base" == ".cache" ]] && continue

    if [[ -d "$src" ]]; then
      cp -a "$src" "$OUT_DIR/$base"
      continue
    fi

    if [[ "$base" == *.safetensors ]]; then
      link_or_copy "$src" "$OUT_DIR/$base"
    else
      cp -a "$src" "$OUT_DIR/$base"
    fi
  done
}

copy_mtp_sidecar() {
  local src="${DONOR_DIR}/${DONOR_MTP_FILE}"
  local dst="${OUT_DIR}/${OUT_MTP_FILE}"

  [[ -f "$src" ]] || die "missing donor MTP file: ${src}"
  [[ ! -e "$dst" ]] || die "target/output already has ${OUT_MTP_FILE}; refusing to overwrite"

  echo "==> Adding MTP sidecar: ${OUT_MTP_FILE}"
  link_or_copy "$src" "$dst"
}

patch_metadata() {
  echo "==> Patching model.safetensors.index.json and config.json"

  py scripts/patch_metadata.py \
    --out-dir "$OUT_DIR" \
    --mtp-file "$OUT_MTP_FILE" \
    --donor-repo "$DONOR_REPO" \
    --target-repo "$TARGET_REPO"
}

smoke_check() {
  echo "==> Smoke check"

  py scripts/smoke_check.py \
    --out-dir "$OUT_DIR" \
    --mtp-file "$OUT_MTP_FILE"
}

main() {
  if [[ "$USE_UV_HF" == "1" ]]; then
    ensure_uv
  else
    need "$HF_BIN"
  fi
  ensure_uv

  download_target
  download_donor
  prepare_out
  copy_target_repo
  copy_mtp_sidecar
  patch_metadata
  smoke_check

  echo
  echo "DONE: ${OUT_DIR}"
  echo "Next:"
  echo "  make start"
  echo "  make logs"
  echo "  make test"
}

main "$@"
