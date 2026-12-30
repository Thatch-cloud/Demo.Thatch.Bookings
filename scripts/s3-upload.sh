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
aws configure set default.s3.addressing_style path >/dev/null 2>&1 || true

echo "==> Ensuring bucket s3://${BUCKET} exists at ${S3_ENDPOINT}"
aws --endpoint-url "${S3_ENDPOINT}" s3 mb "s3://${BUCKET}" 2>/dev/null || true

case "${EXAMPLE}" in
  00-smoke)
    aws --endpoint-url "${S3_ENDPOINT}" s3 cp \
      "${EXAMPLE_DIR}/sample-data/" \
      "s3://${BUCKET}/demos/00-smoke/dataset/" --recursive
    ;;
  01-train-from-scratch)
    aws --endpoint-url "${S3_ENDPOINT}" s3 cp \
      "${EXAMPLE_DIR}/sample-data/dataset/" \
      "s3://${BUCKET}/demos/01-train-from-scratch/dataset/" --recursive
    aws --endpoint-url "${S3_ENDPOINT}" s3 cp \
      "${EXAMPLE_DIR}/sample-data/config/" \
      "s3://${BUCKET}/demos/01-train-from-scratch/config/" --recursive
    ;;
  02-finetune-lora)
    aws --endpoint-url "${S3_ENDPOINT}" s3 cp \
      "${EXAMPLE_DIR}/sample-data/dataset/" \
      "s3://${BUCKET}/demos/02-finetune-lora/dataset/" --recursive
    if [ -n "${WEIGHTS_DIR}" ]; then
      aws --endpoint-url "${S3_ENDPOINT}" s3 cp \
        "${WEIGHTS_DIR}/" \
        "s3://${BUCKET}/models/base-finetune/" --recursive
    else
      echo "Note: pass a second argument [local-weights-dir] to upload base model weights to s3://${BUCKET}/models/base-finetune/"
    fi
    ;;
  03-chat-qwen3.8)
    aws --endpoint-url "${S3_ENDPOINT}" s3 cp \
      "${EXAMPLE_DIR}/sample-data/prompts/" \
      "s3://${BUCKET}/demos/03-chat-qwen3.8/prompts/" --recursive
    if [ -n "${WEIGHTS_DIR}" ]; then
      aws --endpoint-url "${S3_ENDPOINT}" s3 cp \
        "${WEIGHTS_DIR}/" \
        "s3://${BUCKET}/models/qwen3.8/" --recursive
    else
      echo "Note: pass a second argument [local-weights-dir] to upload Qwen3.8 weights to s3://${BUCKET}/models/qwen3.8/"
    fi
    ;;
  04-image-ocr)
    IMG_DIR="${EXAMPLE_DIR}/sample-data/images"
    if [ ! -d "${IMG_DIR}" ] || [ -z "$(ls -A "${IMG_DIR}" 2>/dev/null || true)" ]; then
      echo "==> Generating synthetic sample invoice/receipt PNGs"
      python3 "${EXAMPLE_DIR}/sample-data/generate_sample_images.py" "${IMG_DIR}"
    fi
    aws --endpoint-url "${S3_ENDPOINT}" s3 cp \
      "${IMG_DIR}/" \
      "s3://${BUCKET}/demos/04-image-ocr/images/" --recursive
    if [ -n "${WEIGHTS_DIR}" ]; then
      aws --endpoint-url "${S3_ENDPOINT}" s3 cp \
        "${WEIGHTS_DIR}/" \
        "s3://${BUCKET}/models/ocr/" --recursive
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
aws --endpoint-url "${S3_ENDPOINT}" s3 ls "s3://${BUCKET}/demos/${EXAMPLE}/" --recursive
