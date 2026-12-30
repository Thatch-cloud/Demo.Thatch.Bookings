# 02 — LoRA Fine-Tuning

Fine-tunes a base causal language model with **LoRA (Low-Rank Adaptation)** using base weights and instruction data staged from `s3.thatch.cloud`:

- **Input channel `weights` (`/thatch/in/weights/`):** Base Hugging Face checkpoint (e.g. Qwen2.5, Qwen3, Llama, SmolLM) uploaded once to `s3://thatch-t-<tenant_id_lower>/models/base-finetune/`.
- **Input channel `dataset` (`/thatch/in/dataset/`):** `instructions.jsonl` (`{"prompt": "...", "response": "..."}` per line).
- **Outputs (`/thatch/out/`):**
  - `adapter/` — saved PEFT LoRA adapter (`adapter_model.safetensors`, `adapter_config.json`) + tokenizer
  - `metrics.json` — trainable vs frozen parameter counts, epoch loss curve, elapsed time, and hardware probe
- **Logs (`/thatch/logs/finetune.log`):** full training log staged out to `<output>_logs/finetune.log`.

> **Local quick test:** If you run `./scripts/run-local.sh 02-finetune-lora` without passing a local weights folder, the script automatically builds a tiny in-memory `Qwen2` base model and runs a real `peft` LoRA training loop so you can verify the container offline before uploading multi-GB base weights. When `/thatch/in/weights/` is mounted (as in a Thatch booking), it strictly requires real staged weights (`local_files_only=True`).

## Stage base weights once to `s3.thatch.cloud`

```bash
# Example: download a base model locally once (e.g. Qwen/Qwen2.5-0.5B-Instruct)
huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct --local-dir ./weights/base-finetune

# Upload dataset + base weights to your tenant S3 bucket
source .env
./scripts/s3-upload.sh 02-finetune-lora ./weights/base-finetune
```

## Build, push, and launch on Thatch

```bash
./scripts/build-and-push.sh 02-finetune-lora v1
./scripts/submit-booking.sh 02-finetune-lora "<PRINTED_DIGEST_REF>" finetune-run-001
# After booking finishes:
./scripts/s3-download.sh finetune-run-001
```
