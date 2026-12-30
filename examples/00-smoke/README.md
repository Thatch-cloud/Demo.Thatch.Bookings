# 00 — Pipeline Smoke Test

A tiny, fast-building container (`python:3.12-slim`) that proves the full three-stage Thatch booking pipeline in under 60 seconds:

1. **Stage in:** reads every file under `/thatch/in/dataset/`.
2. **Execute (air-gapped):** inspects attached Tenstorrent `/dev/tenstorrent/*` device nodes (and `ttnn` if present), verifies network isolation, computes SHA-256 digests and line counts of staged inputs.
3. **Stage out:** writes `summary.json` and transformed copies to `/thatch/out/` and execution logs to `/thatch/logs/run.log`.

## Run locally (sandbox parity)

```bash
./scripts/run-local.sh 00-smoke
```

## Run on Thatch

```bash
source .env
./scripts/s3-upload.sh 00-smoke
./scripts/build-and-push.sh 00-smoke v1
./scripts/submit-booking.sh 00-smoke "<PRINTED_DIGEST_REF>" smoke-run-001
# After booking finishes:
./scripts/s3-download.sh smoke-run-001
```
