# 04 — Image Processing & Document OCR

Runs air-gapped batch OCR over document images staged from `s3.thatch.cloud`:

- **Input channel `images` (`/thatch/in/images/`):** PNG, JPG, TIFF, or WEBP document scans (invoices, receipts, labels, forms).
- **Input channel `weights` (`/thatch/in/weights/`, optional):**
  - **Neural OCR mode:** stage a Hugging Face OCR checkpoint (e.g. `microsoft/trocr-base-printed`, `microsoft/trocr-large-printed`, or a Vision-Language OCR model) to `s3://thatch-t-<tenant_id_lower>/models/ocr/` and add the `weights` input channel.
  - **Built-in offline OCR mode (default when no `weights` channel is staged):** runs offline Pillow image normalization + **Tesseract OCR** (`stdin -> stdout`, zero temp files) with word-level confidence scoring so you can run real document OCR end-to-end immediately with zero weight downloads!
- **Outputs (`/thatch/out/`):**
  - `ocr_results.jsonl` — structured extraction per document (filename, dimensions, extracted text, mean confidence, elapsed time)
  - `texts/<image_stem>.txt` — plain-text transcript for each image
  - `summary.json` — batch statistics and hardware telemetry
- **Logs (`/thatch/logs/ocr.log`):** execution log staged out to `<output>_logs/ocr.log`.

## Run locally (sandbox parity)

`run-local.sh` automatically generates 3 synthetic invoice/receipt/shipping-label PNGs and runs real OCR inside `--network none --read-only`:

```bash
./scripts/run-local.sh 04-image-ocr
```

## Run on Thatch

```bash
source .env

# Option A: built-in offline OCR (no weights upload required)
./scripts/s3-upload.sh 04-image-ocr
./scripts/build-and-push.sh 04-image-ocr v1
./scripts/submit-booking.sh 04-image-ocr "<PRINTED_DIGEST_REF>" ocr-run-001

# Option B: neural TrOCR / VLM weights staged in S3
# huggingface-cli download microsoft/trocr-base-printed --local-dir ./weights/ocr
# ./scripts/s3-upload.sh 04-image-ocr ./weights/ocr
# (add the `weights` channel pointing to thatch://tenants/<tenant_id_lower>/models/ocr/)

# After booking finishes:
./scripts/s3-download.sh ocr-run-001
```
