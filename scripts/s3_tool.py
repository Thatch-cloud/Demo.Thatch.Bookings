#!/usr/bin/env python3
"""Zero-dependency Python 3 stdlib SigV4 S3 helper (fallback when aws CLI is not installed)."""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import http.client
import os
import pathlib
import sys
import urllib.parse
import xml.etree.ElementTree as ET


def _hmac(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def _sign(
    method: str,
    endpoint: str,
    path: str,
    query: dict[str, str],
    payload: bytes,
    access_key: str,
    secret_key: str,
    region: str,
) -> tuple[str, dict[str, str]]:
    parsed = urllib.parse.urlparse(endpoint.rstrip("/"))
    host = parsed.netloc
    now = dt.datetime.now(dt.timezone.utc)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = now.strftime("%Y%m%d")

    encoded_path = "/".join(
        urllib.parse.quote(seg, safe="-_.~") for seg in path.split("/")
    )
    if not encoded_path.startswith("/"):
        encoded_path = "/" + encoded_path

    canonical_query = "&".join(
        f"{urllib.parse.quote(k, safe='-_.~')}={urllib.parse.quote(v, safe='-_.~')}"
        for k, v in sorted(query.items())
    )
    payload_hash = (
        "UNSIGNED-PAYLOAD"
        if endpoint.startswith("https://")
        else hashlib.sha256(payload).hexdigest()
    )
    canonical_headers = (
        f"host:{host}\n"
        f"x-amz-content-sha256:{payload_hash}\n"
        f"x-amz-date:{amz_date}\n"
    )
    signed_headers = "host;x-amz-content-sha256;x-amz-date"
    canonical_request = (
        f"{method}\n{encoded_path}\n{canonical_query}\n"
        f"{canonical_headers}\n{signed_headers}\n{payload_hash}"
    )
    scope = f"{date_stamp}/{region}/s3/aws4_request"
    string_to_sign = (
        f"AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n"
        f"{hashlib.sha256(canonical_request.encode('utf-8')).hexdigest()}"
    )
    k_date = _hmac(f"AWS4{secret_key}".encode("utf-8"), date_stamp)
    k_region = _hmac(k_date, region)
    k_service = _hmac(k_region, "s3")
    k_signing = _hmac(k_service, "aws4_request")
    signature = hmac.new(
        k_signing, string_to_sign.encode("utf-8"), hashlib.sha256
    ).hexdigest()

    headers = {
        "Host": host,
        "x-amz-date": amz_date,
        "x-amz-content-sha256": payload_hash,
        "Authorization": (
            f"AWS4-HMAC-SHA256 Credential={access_key}/{scope}, "
            f"SignedHeaders={signed_headers}, Signature={signature}"
        ),
    }
    url = f"{endpoint.rstrip('/')}{encoded_path}"
    if canonical_query:
        url = f"{url}?{canonical_query}"
    return url, headers


def s3_request(
    method: str,
    bucket: str,
    key: str = "",
    query: dict[str, str] | None = None,
    payload: bytes = b"",
) -> tuple[int, bytes]:
    endpoint = os.environ.get("THATCH_S3_ENDPOINT", "https://s3.thatch.cloud")
    access_key = os.environ["AWS_ACCESS_KEY_ID"]
    secret_key = os.environ["AWS_SECRET_ACCESS_KEY"]
    region = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
    path = f"/{bucket}/{key.lstrip('/')}" if key else f"/{bucket}"
    url, headers = _sign(
        method, endpoint, path, query or {}, payload, access_key, secret_key, region
    )
    parsed = urllib.parse.urlparse(url)
    target = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    conn_cls = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    conn = conn_cls(parsed.netloc, timeout=60)
    try:
        req_headers = dict(headers)
        if method == "PUT":
            req_headers["Content-Length"] = str(len(payload))
        conn.request(method, target, body=payload if method == "PUT" else None, headers=req_headers)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def cmd_mb(bucket: str) -> None:
    head_status, _ = s3_request("HEAD", bucket)
    if head_status == 200:
        return
    status, body = s3_request("PUT", bucket)
    if status in (200, 204, 409):
        return
    raise RuntimeError(f"mb s3://{bucket} failed: HTTP {status} {body.decode('utf-8', 'replace')}")


def cmd_upload(local_dir: pathlib.Path, bucket: str, prefix: str) -> None:
    prefix = prefix.strip("/")
    count = 0
    for path in sorted(local_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(local_dir).as_posix()
        key = f"{prefix}/{rel}" if prefix else rel
        data = path.read_bytes()
        status, body = s3_request("PUT", bucket, key, payload=data)
        if status not in (200, 204):
            raise RuntimeError(
                f"upload {key} failed: HTTP {status} {body.decode('utf-8', 'replace')}"
            )
        print(f"upload: {path} -> s3://{bucket}/{key} ({len(data)} bytes)")
        count += 1
    if count == 0:
        raise RuntimeError(f"no files found under {local_dir}")


def list_keys(bucket: str, prefix: str) -> list[tuple[str, int]]:
    keys: list[tuple[str, int]] = []
    token: str | None = None
    while True:
        query = {"list-type": "2", "prefix": prefix.lstrip("/")}
        if token:
            query["continuation-token"] = token
        status, body = s3_request("GET", bucket, "", query=query)
        if status != 200:
            raise RuntimeError(
                f"ls s3://{bucket}/{prefix} failed: HTTP {status} {body.decode('utf-8', 'replace')}"
            )
        root = ET.fromstring(body)
        ns = {"s3": root.tag.split("}")[0].strip("{")} if "}" in root.tag else {}
        def find_all(node: ET.Element, name: str) -> list[ET.Element]:
            return node.findall(f"s3:{name}", ns) if ns else node.findall(name)
        def find_text(node: ET.Element, name: str) -> str | None:
            el = node.find(f"s3:{name}", ns) if ns else node.find(name)
            return el.text if el is not None else None
        for item in find_all(root, "Contents"):
            k = find_text(item, "Key")
            sz = int(find_text(item, "Size") or "0")
            if k:
                keys.append((k, sz))
        truncated = (find_text(root, "IsTruncated") or "").lower() == "true"
        token = find_text(root, "NextContinuationToken")
        if not truncated or not token:
            break
    return keys


def cmd_ls(bucket: str, prefix: str) -> None:
    for key, size in list_keys(bucket, prefix):
        print(f"{size:>10}  s3://{bucket}/{key}")


def cmd_download(bucket: str, prefix: str, dest_dir: pathlib.Path) -> None:
    norm_prefix = prefix.lstrip("/")
    keys = list_keys(bucket, norm_prefix)
    for key, _ in keys:
        if key.endswith("/"):
            continue
        rel = key[len(norm_prefix) :].lstrip("/") if key.startswith(norm_prefix) else key
        out_path = dest_dir / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        status, body = s3_request("GET", bucket, key)
        if status != 200:
            raise RuntimeError(
                f"download {key} failed: HTTP {status} {body.decode('utf-8', 'replace')}"
            )
        out_path.write_bytes(body)
        print(f"download: s3://{bucket}/{key} -> {out_path} ({len(body)} bytes)")


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "Usage: s3_tool.py mb <bucket> | upload <dir> <bucket> <prefix> | "
            "ls <bucket> <prefix> | download <bucket> <prefix> <dest_dir>",
            file=sys.stderr,
        )
        return 1
    cmd = sys.argv[1]
    if cmd == "mb":
        cmd_mb(sys.argv[2])
    elif cmd == "upload":
        cmd_upload(pathlib.Path(sys.argv[2]), sys.argv[3], sys.argv[4])
    elif cmd == "ls":
        cmd_ls(sys.argv[2], sys.argv[3])
    elif cmd == "download":
        cmd_download(sys.argv[2], sys.argv[3], pathlib.Path(sys.argv[4]))
    else:
        raise RuntimeError(f"unknown subcommand: {cmd}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
