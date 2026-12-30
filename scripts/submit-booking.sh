#!/usr/bin/env bash
set -euo pipefail

EXAMPLE="${1:-}"
IMAGE_DIGEST_REF="${2:-}"
RUN_NAME="${3:-}"
MODE="${4:-}"

if [ -z "${EXAMPLE}" ] || [ -z "${IMAGE_DIGEST_REF}" ] || [ -z "${RUN_NAME}" ]; then
  echo "Usage: $0 <example-name> <image@sha256:...> <run-name> [--submit]" >&2
  echo "By default prints the rendered JSON payload and Portal form values." >&2
  echo "Pass --submit with THATCH_CONTROL_TOKEN set to POST directly to /v1/hardware-shape/bookings." >&2
  exit 1
fi

case "${IMAGE_DIGEST_REF}" in
  *@sha256:*) ;;
  *)
    echo "Error: image must be pinned by immutable @sha256: digest, got: ${IMAGE_DIGEST_REF}" >&2
    exit 1
    ;;
esac

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TEMPLATE="${REPO_ROOT}/examples/${EXAMPLE}/booking.template.json"
if [ ! -f "${TEMPLATE}" ]; then
  echo "No booking.template.json found at ${TEMPLATE}" >&2
  exit 1
fi

: "${THATCH_TENANT_ID:?Set THATCH_TENANT_ID (lowercase 26-char ULID) in .env}"
TENANT_LOWER="$(printf '%s' "${THATCH_TENANT_ID}" | tr '[:upper:]' '[:lower:]')"
API_URL="${THATCH_API_URL:-https://api.thatch.cloud}"

PAYLOAD="$(
  sed \
    -e "s|__TENANT_ID_LOWER__|${TENANT_LOWER}|g" \
    -e "s|__IMAGE_DIGEST__|${IMAGE_DIGEST_REF}|g" \
    -e "s|__RUN_NAME__|${RUN_NAME}|g" \
    "${TEMPLATE}"
)"

echo "==> Rendered booking payload:"
printf '%s\n' "${PAYLOAD}"

if [ "${MODE}" = "--submit" ]; then
  : "${THATCH_CONTROL_TOKEN:?Set THATCH_CONTROL_TOKEN to submit via API (inference keys thatch_sk_... are rejected)}"
  echo ""
  echo "==> Submitting booking to ${API_URL}/v1/hardware-shape/bookings"
  curl -sS -f -X POST "${API_URL}/v1/hardware-shape/bookings" \
    -H "Authorization: Bearer ${THATCH_CONTROL_TOKEN}" \
    -H "Content-Type: application/json" \
    -H "Accept: application/json" \
    -d "${PAYLOAD}" | jq .
else
  echo ""
  echo "Next: open https://app.thatch.cloud -> Card bookings -> New card booking"
  echo "and enter the fields above (or re-run with --submit and THATCH_CONTROL_TOKEN set)."
fi
