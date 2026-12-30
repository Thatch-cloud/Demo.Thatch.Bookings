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

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
S3_TOOL="${REPO_ROOT}/scripts/s3_tool.py"
TENANT_LOWER="$(printf '%s' "${THATCH_TENANT_ID}" | tr '[:upper:]' '[:lower:]')"
S3_ENDPOINT="${THATCH_S3_ENDPOINT:-https://s3.thatch.cloud}"
BUCKET="thatch-t-${TENANT_LOWER}"

export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-us-east-1}"
export THATCH_S3_ENDPOINT="${S3_ENDPOINT}"

mkdir -p "${DEST_DIR}"

echo "==> Listing outputs at s3://${BUCKET}/out/${RUN_NAME}/"
if command -v aws >/dev/null 2>&1; then
  aws configure set default.s3.addressing_style path >/dev/null 2>&1 || true
  aws --endpoint-url "${S3_ENDPOINT}" s3 ls "s3://${BUCKET}/out/${RUN_NAME}/" --recursive
  echo "==> Downloading outputs and logs to ${DEST_DIR}"
  aws --endpoint-url "${S3_ENDPOINT}" s3 cp \
    "s3://${BUCKET}/out/${RUN_NAME}/" \
    "${DEST_DIR}/" --recursive
else
  python3 "${S3_TOOL}" ls "${BUCKET}" "out/${RUN_NAME}/"
  echo "==> Downloading outputs and logs to ${DEST_DIR}"
  python3 "${S3_TOOL}" download "${BUCKET}" "out/${RUN_NAME}/" "${DEST_DIR}"
fi

echo "==> Done. Local files in ${DEST_DIR}:"
find "${DEST_DIR}" -maxdepth 4 -type f | sort
