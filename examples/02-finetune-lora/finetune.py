#!/usr/bin/env python3
"""Offline LoRA fine-tuning job for Thatch Tenstorrent bookings."""

from __future__ import annotations

import atexit
import datetime as dt
import glob
import json
import os
import pathlib
import shutil
import sys
import time


def _bootstrap_readonly_tmp() -> None:
    if os.access("/tmp", os.W_OK):
        return
    base = pathlib.Path(os.environ.get("THATCH_LOG_DIR", "/thatch/logs"))
    tmp = base / ".tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    for var in ("TMPDIR", "TEMP", "TMP"):
        os.environ[var] = str(tmp)
    os.environ["HF_HOME"] = str(tmp / "hf")
    os.environ["TORCH_HOME"] = str(tmp / "torch")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(tmp / "inductor")
    atexit.register(shutil.rmtree, tmp, True)


_bootstrap_readonly_tmp()

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM


def detect_hardware() -> dict:
    tt_nodes = sorted(
        p for p in glob.glob("/dev/tenstorrent/*") if not os.path.isdir(p)
    )
    ttnn_available = False
    try:
        import ttnn  # type: ignore  # noqa: F401

        ttnn_available = True
    except Exception:
        ttnn_available = False
    return {
        "tenstorrent_devices": tt_nodes,
        "ttnn_available": ttnn_available,
        "torch_version": torch.__version__,
    }


def load_instructions(dataset_dir: pathlib.Path) -> list[str]:
    samples: list[str] = []
    for path in sorted(dataset_dir.rglob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            prompt = str(row.get("prompt", "")).strip()
            response = str(row.get("response", "")).strip()
            if prompt and response:
                samples.append(f"### Instruction:\n{prompt}\n\n### Response:\n{response}\n")
    if not samples:
        raise RuntimeError(f"No instruction pairs found in {dataset_dir}")
    return samples


def encode_char_batch(texts: list[str], max_len: int = 128) -> list[torch.Tensor]:
    tensors = []
    for text in texts:
        ids = [min(255, b) for b in text.encode("utf-8")][:max_len]
        if len(ids) < 4:
            continue
        tensors.append(torch.tensor([ids], dtype=torch.long))
    return tensors


def main() -> int:
    input_dir = pathlib.Path(os.environ.get("THATCH_INPUT_DIR", "/thatch/in"))
    output_dir = pathlib.Path(os.environ.get("THATCH_OUTPUT_DIR", "/thatch/out"))
    log_dir = pathlib.Path(os.environ.get("THATCH_LOG_DIR", "/thatch/logs"))
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "finetune.log"

    def log(msg: str) -> None:
        line = f"[{dt.datetime.now(dt.timezone.utc).isoformat()}] {msg}"
        print(line, flush=True)
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    return run_finetune(input_dir, output_dir, log)


def run_finetune(input_dir: pathlib.Path, output_dir: pathlib.Path, log) -> int:

    epochs = int(os.environ.get("FINETUNE_EPOCHS", "5"))
    lr = float(os.environ.get("FINETUNE_LR", "2e-4"))
    lora_r = int(os.environ.get("LORA_R", "8"))
    lora_alpha = int(os.environ.get("LORA_ALPHA", "16"))
    max_length = int(os.environ.get("MAX_LENGTH", "256"))

    hw = detect_hardware()
    log(f"Hardware probe: {json.dumps(hw)}")

    samples = load_instructions(input_dir / "dataset")
    log(f"Loaded {len(samples)} instruction training examples")

    weights_dir = input_dir / "weights"
    tokenizer = None
    if weights_dir.exists():
        if not (weights_dir / "config.json").exists():
            log(f"ERROR: {weights_dir} is mounted but missing config.json")
            return 1
        mode = "staged_weights"
        log(f"Loading base model offline from {weights_dir}")
        tokenizer = AutoTokenizer.from_pretrained(
            str(weights_dir), local_files_only=True, use_fast=True
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        base_model = AutoModelForCausalLM.from_pretrained(
            str(weights_dir),
            local_files_only=True,
            torch_dtype=torch.float32,
        )
        batches = [
            tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
            )["input_ids"]
            for text in samples
        ]
    else:
        mode = "synthetic_local_smoke"
        log(
            "No /thatch/in/weights channel mounted — initializing tiny in-memory Qwen2 model "
            "for offline LoRA smoke verification"
        )
        torch.manual_seed(42)
        tiny_cfg = Qwen2Config(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        base_model = Qwen2ForCausalLM(tiny_cfg)
        batches = encode_char_batch(samples, max_len=max_length)

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    log(
        f"Injected LoRA (r={lora_r}, alpha={lora_alpha}): "
        f"trainable={trainable_params:,} / total={total_params:,} "
        f"({100.0 * trainable_params / max(total_params, 1):.2f}%)"
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr
    )
    model.train()
    history = []
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for input_ids in batches:
            outputs = model(input_ids=input_ids, labels=input_ids)
            loss = outputs.loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
        avg_loss = epoch_loss / max(len(batches), 1)
        history.append({"epoch": epoch, "loss": round(avg_loss, 5)})
        log(f"Epoch {epoch}/{epochs} — loss={avg_loss:.4f}")

    elapsed = time.perf_counter() - t0
    adapter_dir = output_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    if tokenizer is not None:
        tokenizer.save_pretrained(str(adapter_dir))

    metrics = {
        "example": "02-finetune-lora",
        "mode": mode,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "hardware": hw,
        "examples_count": len(batches),
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "trainable_parameters": trainable_params,
        "total_parameters": total_params,
        "elapsed_seconds": round(elapsed, 3),
        "initial_loss": history[0]["loss"],
        "final_loss": history[-1]["loss"],
        "history": history,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    log(
        f"Saved LoRA adapter to {adapter_dir} "
        f"(loss {history[0]['loss']:.4f} -> {history[-1]['loss']:.4f} in {elapsed:.2f}s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
