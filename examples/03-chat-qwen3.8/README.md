# 03 — Batch Chat Inference (Qwen3.8 / Qwen Family)

Runs air-gapped batch chat inference against locally staged **Qwen3.8** (or any Qwen2.5 / Qwen3 / Qwen3.8 Hugging Face checkpoint) on Tenstorrent Blackhole cards:

- **Input channel `weights` (`/thatch/in/weights/`):** Staged model weights uploaded once to `s3://thatch-t-<tenant_id_lower>/models/qwen3.8/`.
- **Input channel `prompts` (`/thatch/in/prompts/`):** `prompts.jsonl` with OpenAI-style `messages` arrays (`system` / `user` turns).
- **Outputs (`/thatch/out/`):**
  - `completions.jsonl` — one JSON record per prompt with assistant response, prompt tokens, generated tokens, and latency
  - `benchmark.json` — aggregate prompt-processing (`pp_tok_s`) and token-generation (`tg_tok_s`) throughput + Tenstorrent hardware probe
- **Logs (`/thatch/logs/chat.log`):** run log staged out to `<output>_logs/chat.log`.

## Choosing the right Tenstorrent Blackhole hardware shape

| Model size | Recommended `class` | Cards / VRAM |
|---|---|---|
| Qwen3 / Qwen2.5 `0.5B`–`14B` (or quantized) | `tt-p150-t120.1x1` | 1 × P150B (32 GiB) |
| **Qwen3.8-27B** (TP2) | `tt-p150-t120.1x2` | 2 × P150B (64 GiB) |
| Larger MoE / 70B+ checkpoints (TP4/TP8) | `tt-p150-t120.1x4` / `2x4` | 4–8 × P150B (128–256 GiB) |

> **Using a Tenstorrent `tt-metal` / `vllm-tt` runtime base image:**
> Pass your Tenstorrent runtime image as `BASE_IMAGE` when building:
> ```bash
> ./scripts/build-and-push.sh 03-chat-qwen3.8 v1-tt "<your-tt-metal-or-vllm-tt-base-image>"
> ```
> When `vllm` or `ttnn` is present inside the container alongside `/dev/tenstorrent/*`, `run_chat.py` automatically detects the accelerator environment and uses the offline `vllm` engine when available (falling back cleanly to offline `transformers` otherwise).

## Stage Qwen3.8 weights once to `s3.thatch.cloud`

```bash
# Download your Qwen3.8 checkpoint locally once
huggingface-cli download <qwen3.8-model-repo> --local-dir ./weights/qwen3.8

# Upload prompts + weights to your tenant S3 bucket
source .env
./scripts/s3-upload.sh 03-chat-qwen3.8 ./weights/qwen3.8
```

## Run locally (sandbox parity)

```bash
# Quick local pipeline test (uses a tiny in-memory Qwen2 smoke model when no weights dir is passed):
./scripts/run-local.sh 03-chat-qwen3.8

# Or test locally with real downloaded Qwen weights:
./scripts/run-local.sh 03-chat-qwen3.8 ./weights/qwen3.8
```

## Build, push, and launch on Thatch

```bash
./scripts/build-and-push.sh 03-chat-qwen3.8 v1
./scripts/submit-booking.sh 03-chat-qwen3.8 "<PRINTED_DIGEST_REF>" qwen38-chat-001
# After booking finishes:
./scripts/s3-download.sh qwen38-chat-001
```
