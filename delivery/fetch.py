"""Fetch pinned files on a Windows workstation. Uses only the standard library before decryption."""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import hashlib
import http.client
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / "fungi-vlm"
MANIFEST = HERE / "manifest.json"
GITHUB = "https://github.com/CeCeYNAU/2027/releases/download/"
HOSTS = {
    "files.pythonhosted.org",
    "download.pytorch.org",
    "download-r2.pytorch.org",
    "huggingface.co",
    "www.modelscope.cn",
    "github.com",
}
MIB = 1024**2


def check(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def valid(path, spec):
    return path.is_file() and path.stat().st_size == spec["bytes"] and digest(path) == spec["sha256"]


def obtain(url, offset, length, total):
    """Read exactly one range. A server ignoring a range must never populate another block."""
    parts = urllib.parse.urlsplit(url)
    check(parts.scheme == "https" and parts.netloc in HOSTS, "Unexpected download origin")
    headers = {"Accept-Encoding": "identity", "User-Agent": "Fungi-VLM-Workstation/1.1"}
    last = offset + length - 1
    partial = length != total
    if partial:
        headers["Range"] = f"bytes={offset}-{last}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=65) as r:
        if not r.url.startswith("https://"):
            raise OSError("HTTPS required")
        if r.status == 206:
            if r.headers.get("Content-Range") != f"bytes {offset}-{last}/{total}":
                raise OSError("Incorrect range")
        elif r.status != 200 or partial:
            raise OSError("Range unavailable")
        data = r.read(length + 1)
        if len(data) != length:
            raise OSError("Unexpected payload size")
        return data


def transfer(path, spec, start, length, expected):
    urls = spec["urls"]
    last_error = ""
    for attempt in range(6):
        url = urls[attempt % len(urls)]
        try:
            data = obtain(url, start, length, spec["bytes"])
            if hashlib.sha256(data).hexdigest() != expected:
                raise OSError("Content mismatch")
        except (OSError, EOFError, http.client.HTTPException) as exc:
            last_error = f"{urllib.parse.urlsplit(url).netloc} {type(exc).__name__}"
            if attempt < 5:
                time.sleep(min(2**attempt, 12))
            continue
        with path.open("r+b") as f:
            f.seek(start)
            f.write(data)
        return length
    raise RuntimeError(
        f"Download failed at {spec['name']} byte {start} ({last_error}). Rerun to resume."
    )


def plan_file(folder, spec, block_size):
    name, size = spec["name"], spec["bytes"]
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]*", name), "Invalid filename")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    if target.exists():
        check(
            valid(target, spec), f"Existing file differs, preserve it and move it aside first: {target}"
        )
        return None, []
    blocks = spec.get("blocks", [spec["sha256"]])
    check(len(blocks) == (size + block_size - 1) // block_size, f"Bad block list for {name}")
    path = folder / (name + ".partial")
    check(not path.is_symlink(), f"Refusing linked partial file for {name}")
    pending = []
    fresh = not path.exists()
    with path.open("x+b" if fresh else "rb") as f:
        if fresh:
            f.truncate(size)
        check(f.seek(0, 2) == size, f"Unexpected partial file length for {name}")
        f.seek(0)
        for index, expected in enumerate(blocks):
            start = index * block_size
            length = min(size - start, block_size)
            if not fresh and hashlib.sha256(f.read(length)).hexdigest() == expected:
                continue
            pending.append((path, spec, start, length, expected))
    return (path, target, spec), pending


def fetch_group(label, entries, block_size, jobs, report):
    items, queue, total = [], [], 0
    for folder, spec in entries:
        item, work = plan_file(folder, spec, block_size)
        total += spec["bytes"]
        if item:
            items.append(item)
            queue.extend(work)
    done = total - sum(w[3] for w in queue)
    start = mark = time.monotonic()
    initial = done
    report(f"{label}  {done / MIB:.1f} / {total / MIB:.1f} MiB verified locally")
    pool = futures.ThreadPoolExecutor(max_workers=jobs)
    try:
        tasks = [pool.submit(transfer, *work) for work in queue]
        for task in futures.as_completed(tasks):
            done += task.result()
            now = time.monotonic()
            if now - mark >= 10 or done == total:
                speed = (done - initial) / MIB / max(0.01, now - start)
                report(
                    f"{label}  {100 * done / total:.1f}%   {done / MIB:.1f} / {total / MIB:.1f} MiB   {speed:.1f} MiB/s"
                )
                mark = now
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    for path, target, spec in items:
        check(valid(path, spec), f"Final SHA-256 mismatch for {target.name}")
        check(not target.exists(), f"Destination appeared during download: {target}")
        path.rename(target)
    report(f"{label}  all file hashes verified")


def dataset(resource, manifest, jobs, report):
    data = manifest["data"]
    tag = data["tag"]
    check(re.fullmatch(r"fungi-data-[a-z0-9-]+", tag), "Invalid data tag")
    target = resource / "fungi-data.zip"
    if target.exists():
        check(valid(target, data), f"Preserved mismatching data file. Please move it aside: {target}")
        report("Data archive already matches the release")
        return
    keyfile = resource / (tag + ".key")
    check(keyfile.is_file() and keyfile.stat().st_size == 32, f"Missing 32-byte key file {keyfile}")
    cache = resource / ("cache-" + tag)
    entries = [(cache / "deps", m) for m in manifest["decrypt"]]
    for num, part in enumerate(data["parts"]):
        name = part["name"]
        check(name == f"fungi-data-{num:03}.aes", "Invalid release part order")
        entries.append((cache / "parts", dict(**part, urls=[f"{GITHUB}{tag}/{name}"])))
    fetch_group("GitHub data + PyPI decryption libraries", entries, manifest["block_size"], jobs, report)
    # The parent can remove the temporary directory once the child releases Windows DLLs.
    with tempfile.TemporaryDirectory(prefix="decrypt-", dir=cache) as staging:
        tmp = Path(staging) / "archive.tmp"
        for wheel in manifest["decrypt"]:
            path = cache / "deps" / wheel["name"]
            check(valid(path, wheel), "Decryption component failed verification")
            with zipfile.ZipFile(path) as z:
                z.extractall(staging)
        subprocess.run(
            [sys.executable, "-I", "-B", str(HERE / "unseal.py"), str(resource), staging],
            check=True,
        )
        check(valid(tmp, data), "Decrypted data archive failed SHA-256 verification")
        check(not target.exists(), "Data archive appeared during download")
        tmp.rename(target)
    report("Data authenticated and verified against the original offline archive")


def download(resource, jobs, data_only=False):
    manifest = json.loads(MANIFEST.read_bytes())
    check(manifest["version"] == 1 and 1 <= jobs <= 12, "Invalid version or concurrency")
    data_dir = Path(resource).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    log = PROJECT / "runs" / "download-status.txt"
    log.parent.mkdir(parents=True, exist_ok=True)

    def report(message):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {message}"
        print(line, flush=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    check(manifest["model_id"] == "Qwen/Qwen3-VL-8B-Instruct", "Unexpected backbone")
    model = json.loads((PROJECT / "assets/qwen8b.json").read_bytes())
    check(model["sha"] == manifest["revision"], "Model revision mismatch")
    hashes = set(
        re.findall(r"sha256:([a-f0-9]{64})", (PROJECT / "requirements-win-cu126.lock").read_text("utf8"))
    )
    check(hashes == {m["sha256"] for m in manifest["wheels"]}, "Wheel hashes differ from the lock")
    dataset(data_dir, manifest, jobs, report)
    if data_only:
        return
    params = PROJECT / "models" / manifest["model_id"].split("/")[1]
    entries = [(PROJECT / "wheelhouse", m) for m in manifest["wheels"]]
    entries.extend((params, m) for m in manifest["model"])
    fetch_group("Qwen 8B + Windows CUDA wheels", entries, manifest["block_size"], jobs, report)
    report("Workstation resources ready. No laptop checkpoint was imported.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--data-only", action="store_true")
    download(**vars(parser.parse_args()))
