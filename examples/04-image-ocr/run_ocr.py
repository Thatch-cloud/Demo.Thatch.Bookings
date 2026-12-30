#!/usr/bin/env python3
"""Air-gapped batch image processing & OCR job for Thatch Tenstorrent bookings."""

from __future__ import annotations

import csv
import datetime as dt
import glob
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

from PIL import Image, ImageOps


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"}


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
        "tesseract_available": shutil.which("tesseract") is not None,
    }


def preprocess_for_ocr(image: Image.Image) -> Image.Image:
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    return rgb


def ocr_with_tesseract(image: Image.Image) -> tuple[str, float | None]:
    gray = ImageOps.autocontrast(image.convert("L"))
    buf = io.BytesIO()
    gray.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    txt_proc = subprocess.run(
        ["tesseract", "stdin", "stdout", "--oem", "3", "--psm", "6"],
        input=png_bytes,
        capture_output=True,
        check=True,
    )
    text = txt_proc.stdout.decode("utf-8", errors="replace").strip()

    tsv_proc = subprocess.run(
        ["tesseract", "stdin", "stdout", "--oem", "3", "--psm", "6", "tsv"],
        input=png_bytes,
        capture_output=True,
        check=True,
    )
    tsv_text = tsv_proc.stdout.decode("utf-8", errors="replace")
    confs: list[float] = []
    reader = csv.DictReader(io.StringIO(tsv_text), delimiter="\t")
    for row in reader:
        word = (row.get("text") or "").strip()
        raw_conf = row.get("conf")
        if word and raw_conf is not None:
            try:
                val = float(raw_conf)
                if val >= 0:
                    confs.append(val)
            except ValueError:
                pass
    mean_conf = round(sum(confs) / len(confs), 2) if confs else None
    return text, mean_conf


class NeuralOcrRunner:
    def __init__(self, weights_dir: pathlib.Path, log) -> None:
        import torch
        from transformers import (
            AutoConfig,
            AutoProcessor,
            VisionEncoderDecoderModel,
        )

        self.torch = torch
        cfg = AutoConfig.from_pretrained(str(weights_dir), local_files_only=True)
        self.model_type = getattr(cfg, "model_type", "unknown")
        log(f"Loading neural OCR model offline from {weights_dir} (model_type={self.model_type})")

        self.processor = AutoProcessor.from_pretrained(str(weights_dir), local_files_only=True)
        if self.model_type == "vision-encoder-decoder":
            self.kind = "trocr"
            self.model = VisionEncoderDecoderModel.from_pretrained(
                str(weights_dir), local_files_only=True
            )
        else:
            from transformers import AutoModelForImageTextToText

            self.kind = "vlm"
            self.model = AutoModelForImageTextToText.from_pretrained(
                str(weights_dir), local_files_only=True
            )
        self.model.eval()

    def extract(self, image: Image.Image) -> tuple[str, float | None]:
        with self.torch.no_grad():
            if self.kind == "trocr":
                pixel_values = self.processor(images=image, return_tensors="pt").pixel_values
                generated = self.model.generate(pixel_values, max_new_tokens=128)
                text = self.processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
                return text, None
            prompt = "Extract all text from this document accurately."
            inputs = self.processor(text=prompt, images=image, return_tensors="pt")
            generated = self.model.generate(**inputs, max_new_tokens=256)
            text = self.processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
            return text, None


def main() -> int:
    input_dir = pathlib.Path(os.environ.get("THATCH_INPUT_DIR", "/thatch/in"))
    output_dir = pathlib.Path(os.environ.get("THATCH_OUTPUT_DIR", "/thatch/out"))
    log_dir = pathlib.Path(os.environ.get("THATCH_LOG_DIR", "/thatch/logs"))
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "ocr.log"

    scratch_tmp = None
    if not os.access("/tmp", os.W_OK):
        scratch_tmp = log_dir / ".tmp"
        scratch_tmp.mkdir(parents=True, exist_ok=True)
        for var in ("TMPDIR", "TEMP", "TMP"):
            os.environ[var] = str(scratch_tmp)
        os.environ["HF_HOME"] = str(scratch_tmp / "hf")
        os.environ["TORCH_HOME"] = str(scratch_tmp / "torch")
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(scratch_tmp / "inductor")

    def log(msg: str) -> None:
        line = f"[{dt.datetime.now(dt.timezone.utc).isoformat()}] {msg}"
        print(line, flush=True)
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    try:
        hw = detect_hardware()
        log(f"Hardware probe: {json.dumps(hw)}")

        images_dir = input_dir / "images"
        if not images_dir.exists():
            log(f"ERROR: expected staged images channel at {images_dir}")
            return 1

        image_paths = sorted(
            p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if not image_paths:
            log(f"ERROR: no supported images found under {images_dir}")
            return 1
        log(f"Found {len(image_paths)} image(s) to process")

        weights_dir = input_dir / "weights"
        neural_runner = None
        if weights_dir.exists():
            if not (weights_dir / "config.json").exists():
                log(f"ERROR: {weights_dir} is mounted but missing config.json")
                return 1
            neural_runner = NeuralOcrRunner(weights_dir, log)
            backend = f"neural_{neural_runner.kind}_offline"
        else:
            if not hw["tesseract_available"]:
                log("ERROR: neither staged /thatch/in/weights nor tesseract binary is available")
                return 1
            backend = "tesseract_offline"
            log("No /thatch/in/weights channel mounted — using built-in offline Tesseract OCR")

        texts_dir = output_dir / "texts"
        texts_dir.mkdir(parents=True, exist_ok=True)

        results = []
        t_batch = time.perf_counter()
        for img_path in image_paths:
            rel = img_path.relative_to(images_dir)
            t0 = time.perf_counter()
            with Image.open(img_path) as raw_img:
                img = preprocess_for_ocr(raw_img)
                width, height = img.size
                if neural_runner is not None:
                    text, conf = neural_runner.extract(img)
                else:
                    text, conf = ocr_with_tesseract(img)
            elapsed = time.perf_counter() - t0

            txt_out = texts_dir / rel.with_suffix(".txt")
            txt_out.parent.mkdir(parents=True, exist_ok=True)
            txt_out.write_text(text + "\n", encoding="utf-8")

            record = {
                "file": rel.as_posix(),
                "width": width,
                "height": height,
                "characters": len(text),
                "mean_confidence": conf,
                "elapsed_seconds": round(elapsed, 3),
                "text": text,
            }
            results.append(record)
            log(
                f"OCR {rel.as_posix()} ({width}x{height}): "
                f"{len(text)} chars, conf={conf}, elapsed={elapsed:.2f}s"
            )

        jsonl_path = output_dir / "ocr_results.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as fh:
            for row in results:
                fh.write(json.dumps(row) + "\n")

        summary = {
            "example": "04-image-ocr",
            "backend": backend,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "hardware": hw,
            "images_processed": len(results),
            "total_characters": sum(r["characters"] for r in results),
            "total_elapsed_seconds": round(time.perf_counter() - t_batch, 3),
        }
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        log(f"Wrote {jsonl_path}, {len(results)} text file(s), and summary.json")
        return 0
    finally:
        if scratch_tmp is not None and scratch_tmp.exists():
            shutil.rmtree(scratch_tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
