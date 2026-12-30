#!/usr/bin/env bash
set -euo pipefail

EXAMPLE="${1:-}"
if [ -z "${EXAMPLE}" ]; then
  echo "Usage: $0 <example-name> [local-weights-dir]" >&2
  echo "Examples: 00-smoke | 01-train-from-scratch | 02-finetune-lora | 03-chat-qwen3.8 | 04-image-ocr" >&2
  exit 1
fi

WEIGHTS_DIR="${2:-}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXAMPLE_DIR="${REPO_ROOT}/examples/${EXAMPLE}"
S3_TOOL="${REPO_ROOT}/scripts/s3_tool.py"

if [ ! -d "${EXAMPLE_DIR}" ]; then
  echo "Unknown example: ${EXAMPLE}" >&2
  exit 1
fi

: "${THATCH_TENANT_ID:?Set THATCH_TENANT_ID (lowercase 26-char ULID) in .env}"
: "${AWS_ACCESS_KEY_ID:?Set AWS_ACCESS_KEY_ID in .env}"
: "${AWS_SECRET_ACCESS_KEY:?Set AWS_SECRET_ACCESS_KEY in .env}"

TENANT_LOWER="$(printf '%s' "${THATCH_TENANT_ID}" | tr '[:upper:]' '[:lower:]')"
S3_ENDPOINT="${THATCH_S3_ENDPOINT:-https://s3.thatch.cloud}"
BUCKET="thatch-t-${TENANT_LOWER}"

export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-us-east-1}"
export THATCH_S3_ENDPOINT="${S3_ENDPOINT}"

USE_AWS=0
if command -v aws >/dev/null 2>&1; then
  USE_AWS=1
  aws configure set default.s3.addressing_style path >/dev/null 2>&1 || true
fi

s3_mb() {
  if [ "${USE_AWS}" -eq 1 ]; then
    aws --endpoint-url "${S3_ENDPOINT}" s3 mb "s3://${BUCKET}" 2>/dev/null || true
  else
    python3 "${S3_TOOL}" mb "${BUCKET}"
  fi
}

s3_upload_dir() {
  local src="$1"
  local prefix="$2"
  if [ "${USE_AWS}" -eq 1 ]; then
    aws --endpoint-url "${S3_ENDPOINT}" s3 cp "${src}/" "s3://${BUCKET}/${prefix}/" --recursive
  else
    python3 "${S3_TOOL}" upload "${src}" "${BUCKET}" "${prefix}"
  fi
}

s3_ls_prefix() {
  local prefix="$1"
  if [ "${USE_AWS}" -eq 1 ]; then
    aws --endpoint-url "${S3_ENDPOINT}" s3 ls "s3://${BUCKET}/${prefix}/" --recursive
  else
    python3 "${S3_TOOL}" ls "${BUCKET}" "${prefix}/"
  fi
}

echo "==> Ensuring bucket s3://${BUCKET} exists at ${S3_ENDPOINT}"
s3_mb

case "${EXAMPLE}" in
  00-smoke)
    s3_upload_dir "${EXAMPLE_DIR}/sample-data" "demos/00-smoke/dataset"
    ;;
  01-train-from-scratch)
    s3_upload_dir "${EXAMPLE_DIR}/sample-data/dataset" "demos/01-train-from-scratch/dataset"
    s3_upload_dir "${EXAMPLE_DIR}/sample-data/config" "demos/01-train-from-scratch/config"
    ;;
  02-finetune-lora)
    s3_upload_dir "${EXAMPLE_DIR}/sample-data/dataset" "demos/02-finetune-lora/dataset"
    if [ -n "${WEIGHTS_DIR}" ]; then
      s3_upload_dir "${WEIGHTS_DIR}" "models/base-finetune"
    else
      echo "Note: pass a second argument [local-weights-dir] to upload base model weights to s3://${BUCKET}/models/base-finetune/"
    fi
    ;;
  03-chat-qwen3.8)
    s3_upload_dir "${EXAMPLE_DIR}/sample-data/prompts" "demos/03-chat-qwen3.8/prompts"
    if [ -n "${WEIGHTS_DIR}" ]; then
      s3_upload_dir "${WEIGHTS_DIR}" "models/qwen3.8"
    else
      echo "Note: pass a second argument [local-weights-dir] to upload Qwen3.8 weights to s3://${BUCKET}/models/qwen3.8/"
    fi
    ;;
  04-image-ocr)
    IMG_DIR="${EXAMPLE_DIR}/sample-data/images"
    mkdir -p "${IMG_DIR}"
    if [ -z "$(ls -A "${IMG_DIR}" 2>/dev/null || true)" ]; then
      echo "==> Generating synthetic sample invoice/receipt PNGs"
      if python3 -c "import PIL" >/dev/null 2>&1; then
        python3 "${EXAMPLE_DIR}/sample-data/generate_sample_images.py" "${IMG_DIR}"
      else
        LOCAL_TAG="thatch-demo-04-image-ocr:img-gen"
        docker build -t "${LOCAL_TAG}" "${EXAMPLE_DIR}"
        chmod 0777 "${IMG_DIR}"
        docker run --rm --entrypoint python3 \
          -v "${EXAMPLE_DIR}/sample-data:/sample-data:rw" \
          "${LOCAL_TAG}" /sample-data/generate_sample_images.py /sample-data/images
      fi
    fi
    s3_upload_dir "${IMG_DIR}" "demos/04-image-ocr/images"
    if [ -n "${WEIGHTS_DIR}" ]; then
      s3_upload_dir "${WEIGHTS_DIR}" "models/ocr"
    else
      echo "Note: no OCR weights dir supplied; container will run built-in offline Tesseract fallback unless weights are uploaded to s3://${BUCKET}/models/ocr/"
    fi
    ;;
  *)
    echo "No upload mapping defined for ${EXAMPLE}" >&2
    exit 1
    ;;
esac

echo "==> Uploaded objects under s3://${BUCKET}/demos/${EXAMPLE}/:"
s3_ls_prefix "demos/${EXAMPLE}"
