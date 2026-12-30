#!/usr/bin/env python3
"""Minimal air-gapped booking smoke test for Thatch Tenstorrent cards."""

from __future__ import annotations

import datetime as dt
import glob
import hashlib
import json
import os
import pathlib
import platform
import socket
import sys


def get_dir(env_key: str, default: str) -> pathlib.Path:
    return pathlib.Path(os.environ.get(env_key, default))


def detect_tenstorrent() -> dict:
    devices = sorted(glob.glob("/dev/tenstorrent*")) + sorted(
        glob.glob("/dev/tenstorrent/*")
    )
    devices = sorted(set(devices))
    ttnn_version = None
    try:
        import ttnn  # type: ignore

        ttnn_version = getattr(ttnn, "__version__", "installed")
    except Exception:
        ttnn_version = None
    return {
        "device_nodes": devices,
        "device_count": len(devices),
        "ttnn": ttnn_version,
    }


def check_airgap() -> bool:
    try:
        sock = socket.create_connection(("1.1.1.1", 443), timeout=1.0)
        sock.close()
        return False
    except OSError:
        return True


def main() -> int:
    input_dir = get_dir("THATCH_INPUT_DIR", "/thatch/in")
    output_dir = get_dir("THATCH_OUTPUT_DIR", "/thatch/out")
    log_dir = get_dir("THATCH_LOG_DIR", "/thatch/logs")

    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "run.log"

    def log(msg: str) -> None:
        line = f"[{dt.datetime.now(dt.timezone.utc).isoformat()}] {msg}"
        print(line, flush=True)
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    log("Starting Thatch 00-smoke booking job")
    log(f"Input dir:  {input_dir}")
    log(f"Output dir: {output_dir}")
    log(f"Log dir:    {log_dir}")

    tt_info = detect_tenstorrent()
    airgapped = check_airgap()
    log(f"Tenstorrent probe: {json.dumps(tt_info)}")
    log(f"Air-gapped (network: none verified): {airgapped}")

    dataset_dir = input_dir / "dataset"
    if not dataset_dir.exists():
        log(f"ERROR: expected staged input channel at {dataset_dir}")
        return 1

    processed_dir = output_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    files_summary = []
    for path in sorted(dataset_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(dataset_dir)
        raw = path.read_bytes()
        sha256 = hashlib.sha256(raw).hexdigest()
        text = raw.decode("utf-8", errors="replace")
        lines = text.splitlines()

        out_path = processed_dir / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text.upper(), encoding="utf-8")

        files_summary.append(
            {
                "path": rel.as_posix(),
                "bytes": len(raw),
                "lines": len(lines),
                "sha256": sha256,
            }
        )
        log(f"Processed {rel.as_posix()} ({len(raw)} bytes, {len(lines)} lines)")

    summary = {
        "example": "00-smoke",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "hostname": platform.node(),
        "python": platform.python_version(),
        "uid": os.getuid() if hasattr(os, "getuid") else None,
        "airgapped": airgapped,
        "tenstorrent": tt_info,
        "input_files": files_summary,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log(f"Wrote {summary_path}")
    log("Completed 00-smoke successfully")
    return 0


if __name__ == "__main__":
    sys.exit(main())
