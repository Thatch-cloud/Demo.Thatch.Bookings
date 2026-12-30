#!/usr/bin/env bash
set -euo pipefail

EXAMPLE="${1:-}"
TAG="${2:-v1}"
BASE_IMAGE_OVERRIDE="${3:-}"

if [ -z "${EXAMPLE}" ]; then
  echo "Usage: $0 <example-name> [tag] [base-image-override]" >&2
  echo "Examples: 00-smoke | 01-train-from-scratch | 02-finetune-lora | 03-chat-qwen3.8 | 04-image-ocr" >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXAMPLE_DIR="${REPO_ROOT}/examples/${EXAMPLE}"

if [ ! -f "${EXAMPLE_DIR}/Dockerfile" ]; then
  echo "No Dockerfile found at ${EXAMPLE_DIR}/Dockerfile" >&2
  exit 1
fi

: "${THATCH_TENANT_ID:?Set THATCH_TENANT_ID (lowercase 26-char ULID) in .env}"

TENANT_LOWER="$(printf '%s' "${THATCH_TENANT_ID}" | tr '[:upper:]' '[:lower:]')"
REGISTRY="${THATCH_REGISTRY:-registry.thatch.cloud}"
IMAGE_NAME="demo-${EXAMPLE}"
FULL_REF="${REGISTRY}/tenants/${TENANT_LOWER}/${IMAGE_NAME}:${TAG}"

BUILD_ARGS=()
if [ -n "${BASE_IMAGE_OVERRIDE}" ]; then
  BUILD_ARGS+=(--build-arg "BASE_IMAGE=${BASE_IMAGE_OVERRIDE}")
fi

echo "==> Building ${FULL_REF} for linux/amd64"
docker build --platform linux/amd64 \
  "${BUILD_ARGS[@]}" \
  -t "${FULL_REF}" \
  "${EXAMPLE_DIR}"

echo "==> Pushing ${FULL_REF}"
docker push "${FULL_REF}"

DIGEST_REF="$(docker inspect --format='{{index .RepoDigests 0}}' "${FULL_REF}")"
echo ""
echo "Immutable booking image reference (use this in the Portal or submit-booking.sh):"
echo "  ${DIGEST_REF}"
