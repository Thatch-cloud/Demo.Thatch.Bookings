#!/usr/bin/env python3
"""Train a compact causal Transformer language model from scratch inside a Thatch booking."""

from __future__ import annotations

import atexit
import datetime as dt
import glob
import json
import math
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
    os.environ["TORCH_HOME"] = str(tmp / "torch")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(tmp / "inductor")
    atexit.register(shutil.rmtree, tmp, True)


_bootstrap_readonly_tmp()

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_CONFIG = {
    "seed": 42,
    "epochs": 8,
    "batch_size": 16,
    "block_size": 64,
    "d_model": 128,
    "n_heads": 4,
    "n_layers": 2,
    "learning_rate": 3e-3,
    "sample_prompt": "Thatch ",
    "sample_tokens": 120,
}


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, block_size: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        mask = torch.tril(torch.ones(block_size, block_size)).view(
            1, 1, block_size, block_size
        )
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att.masked_fill(self.mask[:, :, :seqlen, :seqlen] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        out = (att @ v).transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        return self.proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, block_size: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, block_size)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyCausalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, block_size) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, seqlen = idx.shape
        pos = torch.arange(0, seqlen, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        for _ in range(max_new_tokens):
            cond = idx[:, -self.block_size :]
            logits = self(cond)[:, -1, :]
            probs = F.softmax(logits / 0.8, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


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
        "torch_threads": torch.get_num_threads(),
    }


def load_corpus(dataset_dir: pathlib.Path) -> str:
    texts: list[str] = []
    for path in sorted(dataset_dir.rglob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "text" in record:
                texts.append(str(record["text"]))
    for path in sorted(dataset_dir.rglob("*.txt")):
        texts.append(path.read_text(encoding="utf-8"))
    if not texts:
        raise RuntimeError(f"No .jsonl or .txt training files found in {dataset_dir}")
    return "\n\n".join(texts) + "\n"


def main() -> int:
    input_dir = pathlib.Path(os.environ.get("THATCH_INPUT_DIR", "/thatch/in"))
    output_dir = pathlib.Path(os.environ.get("THATCH_OUTPUT_DIR", "/thatch/out"))
    log_dir = pathlib.Path(os.environ.get("THATCH_LOG_DIR", "/thatch/logs"))
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "train.log"

    def log(msg: str) -> None:
        line = f"[{dt.datetime.now(dt.timezone.utc).isoformat()}] {msg}"
        print(line, flush=True)
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    cfg = dict(DEFAULT_CONFIG)
    cfg_path = input_dir / "config" / "train_config.json"
    if cfg_path.exists():
        cfg.update(json.loads(cfg_path.read_text(encoding="utf-8")))
        log(f"Loaded training config from {cfg_path}")
    else:
        log("No train_config.json staged; using defaults")

    hw = detect_hardware()
    log(f"Hardware probe: {json.dumps(hw)}")

    torch.manual_seed(int(cfg["seed"]))
    corpus = load_corpus(input_dir / "dataset")
    chars = sorted(set(corpus))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[ch] for ch in corpus], dtype=torch.long)

    block_size = min(int(cfg["block_size"]), max(8, len(data) // 4))
    if len(data) <= block_size + 1:
        raise RuntimeError(f"Corpus too small ({len(data)} tokens) for block_size={block_size}")

    model = TinyCausalLM(
        vocab_size=len(chars),
        block_size=block_size,
        d_model=int(cfg["d_model"]),
        n_heads=int(cfg["n_heads"]),
        n_layers=int(cfg["n_layers"]),
    )
    param_count = sum(p.numel() for p in model.parameters())
    log(
        f"Initialized TinyCausalLM: vocab={len(chars)} block_size={block_size} params={param_count:,}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["learning_rate"]))
    batch_size = int(cfg["batch_size"])
    epochs = int(cfg["epochs"])
    steps_per_epoch = max(4, (len(data) - block_size) // max(1, batch_size))

    history = []
    t_start = time.perf_counter()
    total_tokens = 0
    model.train()
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for _ in range(steps_per_epoch):
            starts = torch.randint(0, len(data) - block_size - 1, (batch_size,))
            xb = torch.stack([data[i : i + block_size] for i in starts])
            yb = torch.stack([data[i + 1 : i + block_size + 1] for i in starts])
            logits = model(xb)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            total_tokens += batch_size * block_size
        avg_loss = epoch_loss / steps_per_epoch
        history.append({"epoch": epoch, "loss": round(avg_loss, 5)})
        log(f"Epoch {epoch}/{epochs} — loss={avg_loss:.4f}")

    elapsed = time.perf_counter() - t_start
    tok_per_sec = total_tokens / max(elapsed, 1e-6)

    model.eval()
    prompt_text = str(cfg["sample_prompt"])
    prompt_ids = [stoi.get(ch, 0) for ch in prompt_text] or [0]
    gen_ids = model.generate(
        torch.tensor([prompt_ids], dtype=torch.long),
        max_new_tokens=int(cfg["sample_tokens"]),
    )[0].tolist()
    generated = "".join(itos[i] for i in gen_ids)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "vocab_size": len(chars),
                "block_size": block_size,
                "d_model": int(cfg["d_model"]),
                "n_heads": int(cfg["n_heads"]),
                "n_layers": int(cfg["n_layers"]),
            },
        },
        output_dir / "model.pt",
    )
    (output_dir / "vocab.json").write_text(
        json.dumps({"stoi": stoi, "itos": {str(k): v for k, v in itos.items()}}, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "sample_generations.txt").write_text(generated + "\n", encoding="utf-8")

    metrics = {
        "example": "01-train-from-scratch",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "hardware": hw,
        "parameters": param_count,
        "corpus_chars": len(corpus),
        "vocab_size": len(chars),
        "total_tokens_trained": total_tokens,
        "elapsed_seconds": round(elapsed, 3),
        "tokens_per_second": round(tok_per_sec, 1),
        "initial_loss": history[0]["loss"],
        "final_loss": history[-1]["loss"],
        "history": history,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    log(
        f"Training complete: {history[0]['loss']:.4f} -> {history[-1]['loss']:.4f} "
        f"in {elapsed:.2f}s ({tok_per_sec:.0f} tok/s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
