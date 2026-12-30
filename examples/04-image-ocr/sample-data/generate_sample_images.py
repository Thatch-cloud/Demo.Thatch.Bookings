#!/usr/bin/env python3
"""Generate clean synthetic invoice, receipt, and shipping-label PNGs for OCR testing."""

from __future__ import annotations

import pathlib
import sys

from PIL import Image, ImageDraw, ImageFont


DOCUMENTS = {
    "invoice_001.png": [
        "THATCH CLOUD COMPUTE LTD",
        "TAX INVOICE #INV-2026-0412",
        "Date: 2026-12-30",
        "Customer: Example Robotics NZ",
        "----------------------------------------",
        "1x Blackhole P150B Booking (2 hrs)  $48.00",
        "Ceph S3 Object Storage (50 GiB)      $5.00",
        "----------------------------------------",
        "TOTAL DUE (NZD):                    $53.00",
    ],
    "receipt_002.png": [
        "SOUTHERN COFFEE ROASTERS",
        "Christchurch, New Zealand",
        "Receipt #88412",
        "Flat White x2          $11.00",
        "Almond Croissant x1     $6.50",
        "TOTAL PAID (EFTPOS)    $17.50",
        "Thank you for visiting!",
    ],
    "shipping_label_003.png": [
        "PRIORITY FREIGHT - FRAGILE HARDWARE",
        "Tracking: NZ-THATCH-99482011",
        "From: Christchurch Assembly Lab",
        "To:   Auckland Edge Datacentre",
        "Weight: 4.8 kg   Boxes: 1 of 1",
    ],
}


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        if pathlib.Path(path).exists():
            return ImageFont.truetype(path, size=size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def render_doc(lines: list[str], dest: pathlib.Path) -> None:
    font = load_font(26)
    img = Image.new("RGB", (900, 80 + len(lines) * 44), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    y = 40
    for line in lines:
        draw.text((40, y), line, fill=(15, 15, 15), font=font)
        y += 44
    img.save(dest, format="PNG")


def main() -> int:
    out_dir = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("./images")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, lines in DOCUMENTS.items():
        render_doc(lines, out_dir / name)
        print(f"Generated {out_dir / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
