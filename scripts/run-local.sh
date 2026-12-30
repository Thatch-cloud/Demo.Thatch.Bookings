#!/usr/bin/env bash
set -euo pipefail

EXAMPLE="${1:-}"
WEIGHTS_DIR="${2:-}"

if [ -z "${EXAMPLE}" ]; then
  echo "Usage: $0 <example-name> [local-weights-dir]" >&2
  echo "Runs the example locally inside Thatch's exact sandbox (--network none --read-only)." >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXAMPLE_DIR="${REPO_ROOT}/examples/${EXAMPLE}"

if [ ! -f "${EXAMPLE_DIR}/Dockerfile" ]; then
  echo "No Dockerfile found at ${EXAMPLE_DIR}/Dockerfile" >&2
  exit 1
fi

WORK_DIR="${REPO_ROOT}/local-run/${EXAMPLE}"
rm -rf "${WORK_DIR}"
mkdir -p "${WORK_DIR}/in" "${WORK_DIR}/out" "${WORK_DIR}/logs"
chmod 0777 "${WORK_DIR}/out" "${WORK_DIR}/logs"

LOCAL_TAG="thatch-demo-${EXAMPLE}:local"
echo "==> Building ${LOCAL_TAG}"
docker build -t "${LOCAL_TAG}" "${EXAMPLE_DIR}"

case "${EXAMPLE}" in
  00-smoke)
    mkdir -p "${WORK_DIR}/in/dataset"
    cp -r "${EXAMPLE_DIR}/sample-data/." "${WORK_DIR}/in/dataset/"
    ;;
  01-train-from-scratch)
    mkdir -p "${WORK_DIR}/in/dataset" "${WORK_DIR}/in/config"
    cp -r "${EXAMPLE_DIR}/sample-data/dataset/." "${WORK_DIR}/in/dataset/"
    cp -r "${EXAMPLE_DIR}/sample-data/config/." "${WORK_DIR}/in/config/"
    ;;
  02-finetune-lora)
    mkdir -p "${WORK_DIR}/in/dataset"
    cp -r "${EXAMPLE_DIR}/sample-data/dataset/." "${WORK_DIR}/in/dataset/"
    if [ -n "${WEIGHTS_DIR}" ]; then
      mkdir -p "${WORK_DIR}/in/weights"
      cp -r "${WEIGHTS_DIR}/." "${WORK_DIR}/in/weights/"
    fi
    ;;
  03-chat-qwen3.8)
    mkdir -p "${WORK_DIR}/in/prompts"
    cp -r "${EXAMPLE_DIR}/sample-data/prompts/." "${WORK_DIR}/in/prompts/"
    if [ -n "${WEIGHTS_DIR}" ]; then
      mkdir -p "${WORK_DIR}/in/weights"
      cp -r "${WEIGHTS_DIR}/." "${WORK_DIR}/in/weights/"
    fi
    ;;
  04-image-ocr)
    IMG_DIR="${EXAMPLE_DIR}/sample-data/images"
    mkdir -p "${IMG_DIR}"
    if [ -z "$(ls -A "${IMG_DIR}" 2>/dev/null || true)" ]; then
      if python3 -c "import PIL" >/dev/null 2>&1; then
        python3 "${EXAMPLE_DIR}/sample-data/generate_sample_images.py" "${IMG_DIR}"
      else
        chmod 0777 "${IMG_DIR}"
        docker run --rm --entrypoint python3 \
          -v "${EXAMPLE_DIR}/sample-data:/sample-data:rw" \
          "${LOCAL_TAG}" /sample-data/generate_sample_images.py /sample-data/images
      fi
    fi
    mkdir -p "${WORK_DIR}/in/images"
    cp -r "${IMG_DIR}/." "${WORK_DIR}/in/images/"
    if [ -n "${WEIGHTS_DIR}" ]; then
      mkdir -p "${WORK_DIR}/in/weights"
      cp -r "${WEIGHTS_DIR}/." "${WORK_DIR}/in/weights/"
    fi
    ;;
  *)
    echo "Unknown example: ${EXAMPLE}" >&2
    exit 1
    ;;
esac

echo "==> Running ${LOCAL_TAG} with --network none --read-only (Thatch sandbox parity)"
docker run --rm \
  --network none \
  --read-only \
  --cap-drop ALL \
  --security-opt no-new-privileges:true \
  -e THATCH_INPUT_DIR=/thatch/in \
  -e THATCH_OUTPUT_DIR=/thatch/out \
  -e THATCH_LOG_DIR=/thatch/logs \
  -v "${WORK_DIR}/in:/thatch/in:ro" \
  -v "${WORK_DIR}/out:/thatch/out:rw" \
  -v "${WORK_DIR}/logs:/thatch/logs:rw" \
  "${LOCAL_TAG}"

echo ""
echo "==> Outputs written to ${WORK_DIR}/out:"
ls -la "${WORK_DIR}/out"
echo ""
echo "==> Logs written to ${WORK_DIR}/logs:"
ls -la "${WORK_DIR}/logs"
