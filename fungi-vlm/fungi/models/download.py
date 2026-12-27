"""Fetch a pinned model before training. Only public model files, never sample data."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import http.client
import json
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BLOCK = 64 * 1024**2
MIB = 1024**2


def manifest(size):
    return json.loads((ROOT / "assets" / f"qwen{int(size)}b.json").read_text(encoding="utf-8"))


def files(spec):
    return [x for x in spec["siblings"] if x["rfilename"] != ".gitattributes"]


def matches(file, meta):
    if not file.is_file() or file.stat().st_size != meta["size"]:
        return False
    if "lfs" in meta:
        with file.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == meta["lfs"]["sha256"]
    content = file.read_bytes()
    header = ("blob " + str(len(content)) + "\0").encode()
    return hashlib.sha1(header + content).hexdigest() == meta["blobId"]


def check_files(size, root):
    root = Path(root)
    spec = manifest(size)
    bad = [
        x["rfilename"]
        for x in files(spec)
        if x["rfilename"] != "README.md" and not matches(root / x["rfilename"], x)
    ]
    if bad:
        raise ValueError(f"缺失或校验失败的模型文件 {bad}，请检查 {root}")
    return spec["sha"]


def download(
    size, out=None, jobs=4, endpoint="https://huggingface.co", check=False, metadata_only=False
):
    spec = manifest(size)
    root = Path(out) if out else ROOT / "models" / spec["id"].split("/")[-1]
    if check:
        print("校验通过", check_files(size, root))
        return
    if not endpoint.startswith("https://"):
        raise ValueError("模型来源必须使用 HTTPS")
    root.mkdir(parents=True, exist_ok=True)
    revision = "master" if endpoint.rstrip("/") == "https://www.modelscope.cn/models" else spec["sha"]
    base = f"{endpoint.rstrip('/')}/{spec['id']}/resolve/{revision}"
    jobs = max(1, min(8, jobs))
    pool = cf.ThreadPoolExecutor(jobs)
    lock = threading.Lock()

    def fetch(meta):
        name = meta["rfilename"]
        if Path(name).name != name:
            raise ValueError(name)
        target = root / name
        if matches(target, meta):
            print(f"Verified {name}", flush=True)
            return
        size_bytes = meta["size"]
        url = f"{base}/{name}"
        if revision == "master" and "lfs" not in meta:
            url = f"https://huggingface.co/{spec['id']}/resolve/{spec['sha']}/{name}"
        tmp = root / f".{name}.{spec['sha'][:10]}.partial"
        state = tmp.with_name(tmp.name + ".json")
        done = set()
        if tmp.exists() and tmp.stat().st_size == size_bytes and state.exists():
            done = set(json.loads(state.read_text(encoding="utf-8")))
        else:
            with tmp.open("wb") as f:
                f.truncate(size_bytes)
        blocks = list(range(0, size_bytes, BLOCK))

        def transfer(start):
            if start in done:
                return
            end = min(size_bytes, start + BLOCK) - 1
            pos = start
            for attempt in range(8):
                try:
                    req = urllib.request.Request(
                        url,
                        headers={
                            "Range": f"bytes={pos}-{end}",
                            "Accept-Encoding": "identity",
                            "User-Agent": "fungi-vlm/1.0",
                        },
                    )
                    with urllib.request.urlopen(req, timeout=100) as response, tmp.open("r+b") as f:
                        if response.status == 206:
                            if response.getheader("Content-Range") != f"bytes {pos}-{end}/{size_bytes}":
                                raise OSError("unexpected response range")
                        elif response.status != 200 or pos or end != size_bytes - 1:
                            raise OSError("server does not support requested range")
                        f.seek(pos)
                        while pos <= end:
                            buf = response.read(min(MIB, end + 1 - pos))
                            if not buf:
                                raise OSError("short read")
                            f.write(buf)
                            pos += len(buf)
                    break
                except (OSError, EOFError, http.client.HTTPException) as exc:
                    if attempt == 7:
                        raise RuntimeError(f"{name} at {pos} failed, rerun to resume") from exc
                    print(f"Retry {name} from {pos}, {type(exc).__name__}", flush=True)
                    time.sleep(min(20, 2**attempt))
            with lock:
                done.add(start)
                marker = state.with_suffix(".new")
                marker.write_text(json.dumps(sorted(done)), encoding="utf-8")
                marker.replace(state)
                if len(blocks) > 1:
                    print(f"{name} {len(done)}/{len(blocks)} blocks", flush=True)

        list(pool.map(transfer, blocks))
        if not matches(tmp, meta):
            state.write_text("[]", encoding="utf-8")
            raise ValueError(f"Checksum failed for {name}. Rerun download.")
        if target.exists():
            backup = target.with_name(target.name + ".mismatch-" + str(time.time_ns()))
            target.rename(backup)
        tmp.replace(target)
        if state.is_file():
            state.unlink()
        print(f"Downloaded and verified {name}", flush=True)

    try:
        for item in sorted(files(spec), key=lambda x: -x["size"]):
            if metadata_only and "lfs" in item:
                continue
            fetch(item)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    print(
        "Metadata verified" if metadata_only else "Model verified",
        spec["id"],
        spec["sha"],
        root,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(2, 8), required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--endpoint", default="https://huggingface.co")
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--metadata-only", action="store_true", help="仅下载小型配置、预处理器和权重索引"
    )
    download(**vars(parser.parse_args()))
