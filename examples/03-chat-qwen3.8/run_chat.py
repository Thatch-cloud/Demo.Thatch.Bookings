#!/usr/bin/env python3
"""Air-gapped batch chat inference runner for Qwen3.8 / Qwen checkpoints on Thatch."""

from __future__ import annotations

import datetime as dt
import glob
import json
import os
import pathlib
import shutil
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM


def detect_hardware() -> dict:
    tt_nodes = sorted(set(glob.glob("/dev/tenstorrent*") + glob.glob("/dev/tenstorrent/*")))
    ttnn_available = False
    vllm_available = False
    try:
        import ttnn  # type: ignore  # noqa: F401

        ttnn_available = True
    except Exception:
        ttnn_available = False
    try:
        import vllm  # type: ignore  # noqa: F401

        vllm_available = True
    except Exception:
        vllm_available = False
    return {
        "tenstorrent_devices": tt_nodes,
        "device_count": len(tt_nodes),
        "ttnn_available": ttnn_available,
        "vllm_available": vllm_available,
        "torch_version": torch.__version__,
    }


def load_prompts(prompts_dir: pathlib.Path) -> list[dict]:
    items: list[dict] = []
    for path in sorted(prompts_dir.rglob("*.jsonl")):
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "messages" not in row:
                raise RuntimeError(f"{path}:{idx} missing 'messages' array")
            items.append(
                {
                    "id": str(row.get("id", f"{path.stem}-{idx}")),
                    "messages": row["messages"],
                    "max_new_tokens": int(
                        row.get("max_new_tokens", os.environ.get("MAX_NEW_TOKENS", "128"))
                    ),
                }
            )
    if not items:
        raise RuntimeError(f"No .jsonl prompt files found in {prompts_dir}")
    return items


def format_fallback_chat(messages: list[dict]) -> str:
    parts = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def run_vllm_offline(
    weights_dir: pathlib.Path,
    prompts: list[dict],
    tp_size: int,
    log,
) -> list[dict]:
    from vllm import LLM, SamplingParams  # type: ignore

    tokenizer = AutoTokenizer.from_pretrained(str(weights_dir), local_files_only=True)
    rendered = []
    for item in prompts:
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            text = tokenizer.apply_chat_template(
                item["messages"], tokenize=False, add_generation_prompt=True
            )
        else:
            text = format_fallback_chat(item["messages"])
        rendered.append(text)

    log(f"Starting offline vLLM engine from {weights_dir} (tensor_parallel_size={tp_size})")
    llm = LLM(model=str(weights_dir), tensor_parallel_size=tp_size)
    max_tokens = max(item["max_new_tokens"] for item in prompts)
    sampling = SamplingParams(temperature=0.2, top_p=0.95, max_tokens=max_tokens)

    t0 = time.perf_counter()
    outputs = llm.generate(rendered, sampling)
    elapsed = time.perf_counter() - t0

    results = []
    for item, out in zip(prompts, outputs):
        comp = out.outputs[0]
        prompt_tokens = len(out.prompt_token_ids)
        gen_tokens = len(comp.token_ids)
        results.append(
            {
                "id": item["id"],
                "messages": item["messages"],
                "response": comp.text,
                "prompt_tokens": prompt_tokens,
                "generated_tokens": gen_tokens,
                "elapsed_seconds": round(elapsed / max(len(prompts), 1), 3),
            }
        )
    return results


def run_transformers_offline(
    weights_dir: pathlib.Path,
    prompts: list[dict],
    log,
) -> list[dict]:
    log(f"Loading Qwen checkpoint offline from {weights_dir}")
    tokenizer = AutoTokenizer.from_pretrained(
        str(weights_dir), local_files_only=True, use_fast=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(weights_dir),
        local_files_only=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )
    model.eval()

    results = []
    for item in prompts:
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            prompt_text = tokenizer.apply_chat_template(
                item["messages"], tokenize=False, add_generation_prompt=True
            )
        else:
            prompt_text = format_fallback_chat(item["messages"])

        encoded = tokenizer(prompt_text, return_tensors="pt")
        prompt_len = int(encoded["input_ids"].shape[1])

        t0 = time.perf_counter()
        with torch.no_grad():
            output_ids = model.generate(
                **encoded,
                max_new_tokens=item["max_new_tokens"],
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        elapsed = time.perf_counter() - t0
        new_ids = output_ids[0][prompt_len:]
        response_text = tokenizer.decode(new_ids, skip_special_tokens=True)

        results.append(
            {
                "id": item["id"],
                "messages": item["messages"],
                "response": response_text,
                "prompt_tokens": prompt_len,
                "generated_tokens": int(new_ids.shape[0]),
                "elapsed_seconds": round(elapsed, 3),
            }
        )
        log(
            f"Completed prompt {item['id']}: prompt_tok={prompt_len} "
            f"gen_tok={int(new_ids.shape[0])} elapsed={elapsed:.2f}s"
        )
    return results


def run_synthetic_qwen_smoke(prompts: list[dict], log) -> list[dict]:
    log(
        "No /thatch/in/weights channel mounted — running tiny in-memory Qwen2 architecture "
        "smoke test (stage real Qwen3.8 weights under /thatch/in/weights for production inference)"
    )
    torch.manual_seed(42)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    model = Qwen2ForCausalLM(cfg)
    model.eval()

    results = []
    for item in prompts:
        prompt_text = format_fallback_chat(item["messages"])
        prompt_bytes = [min(255, b) for b in prompt_text.encode("utf-8")][:128]
        input_ids = torch.tensor([prompt_bytes], dtype=torch.long)
        max_new = min(24, item["max_new_tokens"])

        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(input_ids=input_ids, max_new_tokens=max_new, do_sample=False)
        elapsed = time.perf_counter() - t0
        gen_bytes = out[0][len(prompt_bytes) :].tolist()

        results.append(
            {
                "id": item["id"],
                "messages": item["messages"],
                "response": (
                    "[synthetic Qwen2 smoke output — stage Qwen3.8 weights at "
                    "/thatch/in/weights for real chat text]"
                ),
                "prompt_tokens": len(prompt_bytes),
                "generated_tokens": len(gen_bytes),
                "elapsed_seconds": round(elapsed, 3),
            }
        )
        log(f"Smoke-tested prompt {item['id']} ({len(prompt_bytes)} in -> {len(gen_bytes)} out)")
    return results


def main() -> int:
    input_dir = pathlib.Path(os.environ.get("THATCH_INPUT_DIR", "/thatch/in"))
    output_dir = pathlib.Path(os.environ.get("THATCH_OUTPUT_DIR", "/thatch/out"))
    log_dir = pathlib.Path(os.environ.get("THATCH_LOG_DIR", "/thatch/logs"))
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "chat.log"

    scratch_tmp = None
    if not os.access("/tmp", os.W_OK):
        scratch_tmp = log_dir / ".tmp"
        scratch_tmp.mkdir(parents=True, exist_ok=True)
        os.environ["TMPDIR"] = str(scratch_tmp)
        os.environ["HF_HOME"] = str(scratch_tmp / "hf")

    def log(msg: str) -> None:
        line = f"[{dt.datetime.now(dt.timezone.utc).isoformat()}] {msg}"
        print(line, flush=True)
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    try:
        hw = detect_hardware()
        log(f"Hardware probe: {json.dumps(hw)}")

        prompts = load_prompts(input_dir / "prompts")
        log(f"Loaded {len(prompts)} chat prompts")

        weights_dir = input_dir / "weights"
        if weights_dir.exists():
            if not (weights_dir / "config.json").exists():
                log(f"ERROR: {weights_dir} is mounted but missing config.json")
                return 1
            if hw["vllm_available"] and hw["device_count"] > 0:
                backend = "vllm_tt_offline"
                tp_size = int(os.environ.get("TENSOR_PARALLEL_SIZE", str(hw["device_count"])))
                results = run_vllm_offline(weights_dir, prompts, tp_size, log)
            else:
                backend = "transformers_offline"
                results = run_transformers_offline(weights_dir, prompts, log)
        else:
            backend = "synthetic_qwen_smoke"
            results = run_synthetic_qwen_smoke(prompts, log)

        completions_path = output_dir / "completions.jsonl"
        with completions_path.open("w", encoding="utf-8") as fh:
            for row in results:
                fh.write(json.dumps(row) + "\n")

        total_prompt = sum(r["prompt_tokens"] for r in results)
        total_gen = sum(r["generated_tokens"] for r in results)
        total_elapsed = sum(r["elapsed_seconds"] for r in results)

        benchmark = {
            "example": "03-chat-qwen3.8",
            "backend": backend,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "hardware": hw,
            "prompts_count": len(results),
            "total_prompt_tokens": total_prompt,
            "total_generated_tokens": total_gen,
            "total_elapsed_seconds": round(total_elapsed, 3),
            "aggregate_gen_tok_s": round(total_gen / max(total_elapsed, 1e-6), 2),
        }
        (output_dir / "benchmark.json").write_text(
            json.dumps(benchmark, indent=2) + "\n", encoding="utf-8"
        )
        log(f"Wrote {completions_path} and benchmark.json ({benchmark['aggregate_gen_tok_s']} tok/s)")
        return 0
    finally:
        if scratch_tmp is not None and scratch_tmp.exists():
            shutil.rmtree(scratch_tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
