"""Validate embedded textures and write repaired GLBs without touching the source files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import struct
from pathlib import Path

from PIL import Image

from fungi.io import ROOT, atomic, check, save, savecsv


def fix_glb(raw):
    magic, version, length, n, kind = struct.unpack_from("<4sIII4s", raw)
    check((magic, version, length, kind) == (b"glTF", 2, len(raw), b"JSON"), "GLB 文件头不符合预期")
    doc = json.loads(raw[20 : 20 + n])
    tail = raw[20 + n :]
    nbin, tag = struct.unpack_from("<I4s", tail)
    check(tag == b"BIN\x00" and len(tail) == nbin + 8, "GLB 二进制段不完整")
    check(len(doc["buffers"]) == 1 and "uri" not in doc["buffers"][0], "此工具只支持内嵌资源")
    repaired = 0
    for item in doc["images"]:
        v = doc["bufferViews"][item["bufferView"]]
        start = 8 + v.get("byteOffset", 0)
        frame = tail[start : start + v["byteLength"]]
        with Image.open(io.BytesIO(frame)) as im:
            original = Image.MIME[im.format]
            check(original in ("image/jpeg", "image/png"), "暂不支持该纹理格式")
            im.load()
        if item["mimeType"] != original:
            item["mimeType"] = original
            repaired += 1
    if not repaired:
        return raw, 0
    data = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf8")
    data += b" " * (-len(data) % 4)
    prefix = struct.pack("<4sIII4s", magic, 2, 20 + len(data) + len(tail), len(data), b"JSON")
    # The complete binary chunk is preserved byte-for-byte, including geometry and JPEG stream.
    return prefix + data + tail, repaired


def prepare_models(root, out, audit):
    source = (Path(root) / "raw/models3d").resolve()
    out = Path(out).resolve()
    check(
        not out.is_relative_to(Path(root).resolve()) and not source.is_relative_to(out),
        "修复副本须保存在原数据目录之外的独立目录",
    )
    check(source.is_dir(), f"找不到 {source}")
    with (Path(audit) / "specimens.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = {int(r["specimen"]): r for r in csv.DictReader(f)}
    catalog = []
    different = {}
    for path in sorted(source.glob("*/model_decompressed.glb"), key=lambda p: int(p.parent.name)):
        i = int(path.parent.name)
        raw = path.read_bytes()
        corrected, count = fix_glb(raw)
        dst = out / str(i) / path.name
        check(dst.resolve().is_relative_to(out), "输出路径越界")
        if not dst.exists():
            atomic(dst, corrected)
        check(dst.read_bytes() == corrected, f"副本不同，请检查现有输出 {dst}")
        h = hashlib.sha256(corrected).hexdigest()
        other = different.setdefault(h, i)
        catalog.append(
            dict(
                id=i,
                name_cn=rows[i]["name_cn"],
                scientific=rows[i]["scientific"],
                group=rows[i]["group"],
                n_photos=int(rows[i]["n_photos"]),
                relative=dst.relative_to(out).as_posix(),
                mime_fixed=count,
                duplicate_of=other if other != i else "",
                sha256=h,
                original_sha256=hashlib.sha256(raw).hexdigest(),
            )
        )
        if len(catalog) % 100 == 0:
            print("GLB", len(catalog), flush=True)
    check(catalog, "未找到任何模型")
    summary = dict(
        count=len(catalog),
        fixed=sum(c["mime_fixed"] for c in catalog),
        unique=len(different),
        missing=sorted(set(rows) - {r["id"] for r in catalog}),
        with_real_photos=sum(bool(r["n_photos"]) for r in catalog),
        duplicates=[[r["id"], r["duplicate_of"]] for r in catalog if r["duplicate_of"]],
    )
    savecsv(Path(audit) / "glb_catalog.csv", catalog)
    save(Path(audit) / "glb_summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "数据集")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/models3d")
    parser.add_argument("--audit", type=Path, default=ROOT / "artifacts/audit")
    args = parser.parse_args()
    prepare_models(args.data_root, args.out, args.audit)
