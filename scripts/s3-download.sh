#!/usr/bin/env bash
set -euo pipefail

RUN_NAME="${1:-}"
DEST_DIR="${2:-./results/${RUN_NAME}}"

if [ -z "${RUN_NAME}" ]; then
  echo "Usage: $0 <run-name> [destination-dir]" >&2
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

mkdir -p "${DEST_DIR}"

echo "==> Listing outputs at s3://${BUCKET}/out/${RUN_NAME}/"
aws --endpoint-url "${S3_ENDPOINT}" s3 ls "s3://${BUCKET}/out/${RUN_NAME}/" --recursive

echo "==> Downloading outputs and logs to ${DEST_DIR}"
aws --endpoint-url "${S3_ENDPOINT}" s3 cp \
  "s3://${BUCKET}/out/${RUN_NAME}/" \
  "${DEST_DIR}/" --recursive

echo "==> Done. Local files in ${DEST_DIR}:"
find "${DEST_DIR}" -maxdepth 3 -type f | sort
