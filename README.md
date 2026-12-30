# Thatch Card Bookings — End-to-End Demo

End-to-end runnable examples for running containerised AI workloads on **Thatch Tenstorrent Blackhole** hardware bookings using Thatch's private OCI registry (`registry.thatch.cloud`) and per-tenant Ceph S3 object storage (`s3.thatch.cloud`).

> Full documentation: [docs.thatch.cloud](https://docs.thatch.cloud)

## How Thatch bookings work

Thatch separates **code** from **data & model weights** and executes every booking in three air-gapped stages:

```text
  Your workstation                    Thatch Cloud
  ────────────────                    ────────────
  1. aws s3 cp  ────────────────────► https://s3.thatch.cloud
     (datasets, prompts,              bucket: thatch-t-<tenant_id_lower>
      images, base weights)                      │
                                                 ▼  Stage 1: s3-stage-in
  2. docker push ───────────────────► https://registry.thatch.cloud
     (code-only image,                /tenants/<tenant_id_lower>/<name>@sha256:...
      pinned by @sha256:)                        │
                                                 ▼  Stage 2: Tenstorrent Blackhole card
  3. Launch booking ────────────────► network: none, readOnlyRootFilesystem: true
     (Portal or API)                  /thatch/in/<channel>  (read-only)
                                      /thatch/out           (read-write)
                                      /thatch/logs          (read-write)
                                                 │
                                                 ▼  Stage 3: s3-stage-out
  4. aws s3 cp  ◄──────────────────── s3://thatch-t-<tenant_id_lower>/out/<run>/
     (weights, JSONL, logs)           and .../<run>/_logs/
```

## Examples included

| Example | Use case | S3 Inputs (`/thatch/in/...`) | Outputs (`/thatch/out/...`) | Recommended shape |
|---|---|---|---|---|
| [`examples/00-smoke`](examples/00-smoke) | Fast `<60s` pipeline verification | `dataset` | `summary.json`, `processed/` | `tt-p150-t120.1x1` |
| [`examples/01-train-from-scratch`](examples/01-train-from-scratch) | Train a compact transformer LM from scratch | `dataset`, `config` | `model.pt`, `vocab.json`, `metrics.json` | `tt-p150-t120.1x1` |
| [`examples/02-finetune-lora`](examples/02-finetune-lora) | LoRA fine-tune from staged base weights | `weights`, `dataset` | `adapter/`, `metrics.json` | `tt-p150-t120.1x1` |
| [`examples/03-chat-qwen3.8`](examples/03-chat-qwen3.8) | Batch chat inference (e.g. Qwen3.8) | `weights`, `prompts` | `completions.jsonl`, `benchmark.json` | `tt-p150-t120.1x1` or `1x2` (TP2 for 27B) |
| [`examples/04-image-ocr`](examples/04-image-ocr) | Batch document & image OCR | `images`, `weights` (optional) | `ocr_results.jsonl`, `texts/`, `summary.json` | `tt-p150-t120.1x1` |

## Prerequisites

1. **Organisation account & Storage entitlement** on [app.thatch.cloud](https://app.thatch.cloud).
2. **S3 credentials** minted in **app.thatch.cloud → Storage → Create S3 key**.
3. **Scoped registry pusher credentials** for `registry.thatch.cloud` (provided by Thatch onboarding/support).
4. Local tools: `docker` (with `buildx` for `--platform linux/amd64`), `aws` CLI, `jq`, and `python3`.

## Quickstart (end-to-end in 5 commands)

### 1. Configure environment

```bash
cp .env.example .env
# Edit .env with your lowercase 26-char THATCH_TENANT_ID, S3 key pair, and registry user
source .env

# Configure AWS CLI path-style addressing once for s3.thatch.cloud
aws configure set default.s3.addressing_style path

# Log in to Thatch's private OCI registry
docker login registry.thatch.cloud -u "${THATCH_REGISTRY_USER}"
```

### 2. Test locally inside Thatch's exact sandbox (`--network none --read-only`)

Before pushing or spending card minutes, run any example locally under the exact same filesystem and air-gap constraints:

```bash
./scripts/run-local.sh 00-smoke
```

### 3. Upload inputs to `s3.thatch.cloud`

```bash
./scripts/s3-upload.sh 00-smoke
```

### 4. Build and push the code-only image (`linux/amd64`) and capture its `@sha256:` digest

```bash
./scripts/build-and-push.sh 00-smoke v1
```

This prints the immutable `registry.thatch.cloud/tenants/<tenant_id>/demo-smoke@sha256:...` reference.

### 5. Launch the booking and download results

Render the exact booking JSON payload (and Portal form values) using the printed digest:

```bash
./scripts/submit-booking.sh 00-smoke \
  "registry.thatch.cloud/tenants/${THATCH_TENANT_ID}/demo-smoke@sha256:<DIGEST>" \
  smoke-run-001
```

Launch the booking in **app.thatch.cloud → Card bookings** (or pass `--submit` if using a tenant-admin control token). Once `state` reaches `ended`, download the outputs and logs:

```bash
./scripts/s3-download.sh smoke-run-001 ./results/smoke-run-001
```

## Container contract checklist

Every Dockerfile in this repo follows Thatch's production booking posture:

- **Air-gapped (`network: none`):** All Python packages and system libraries are installed during `docker build`. Hugging Face libraries run with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
- **Read-only root filesystem (`readOnlyRootFilesystem: true`):** `PYTHONDONTWRITEBYTECODE=1`, no writes outside `$THATCH_OUTPUT_DIR` (`/thatch/out`) and `$THATCH_LOG_DIR` (`/thatch/logs`). PyTorch/Transformers jobs bootstrap a temporary `TMPDIR` under `$THATCH_LOG_DIR/.tmp` *before* `import torch` and clean it up via `atexit` so `torch._dynamo` never fails on read-only `/tmp`.
- **User namespace isolation (`hostUsers: false`):** Keep the default container UID `0` (do not set a custom non-root `USER` in booking Dockerfiles). Thatch maps container UID `0` to an unprivileged host UID via Kubernetes user namespaces with all Linux capabilities dropped (`capabilities.drop: ["ALL"]`) and `allowPrivilegeEscalation: false`, while allowing the booking start barrier to `chmod 0700 /run/thatch-wrapper`.
- **Digest-pinned images:** Every booking references `@sha256:<64-hex>`, never a mutable tag.
- **Explicit log capture:** Scripts mirror log lines to `$THATCH_LOG_DIR/run.log` so logs are always staged out to `<output>_logs/`.

## Bringing a Tenstorrent `tt-metal` / `vllm-tt` base image

Every ML example (`01-train-from-scratch`, `02-finetune-lora`, `03-chat-qwen3.8`, `04-image-ocr`) inspects `/dev/tenstorrent/*` and imports `ttnn` automatically when present, and accepts `--build-arg BASE_IMAGE=<your-tt-metal-image>` so you can layer your scripts directly onto your Tenstorrent Blackhole runtime image without changing the S3 staging contract.
