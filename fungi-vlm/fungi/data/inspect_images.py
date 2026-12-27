"""Read every indexed image, validate identity and derive conservative duplicate signals."""

from __future__ import annotations

import argparse
import hashlib
import io
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PureWindowsPath

import numpy as np
from PIL import Image, ImageOps

from fungi.io import check, lines, save, savel, sha256, under

_DCT = np.cos(np.pi / 32 * (np.arange(32) + 0.5) * np.arange(8)[:, None])


def portable(path):
    parts = PureWindowsPath(path).parts
    for prefix in ("raw", "renders"):
        if prefix in parts:
            tail = parts[parts.index(prefix) :]
            check(".." not in tail, f"越界路径 {path}")
            return "/".join(tail)
    raise ValueError(f"无法确定相对路径 {path}")


def image_record(root, rel, kind):
    file = under(root, rel)
    raw = file.read_bytes()
    with Image.open(io.BytesIO(raw)) as image:
        image.load()
        image = ImageOps.exif_transpose(image).convert("RGB")
        width, height = image.size
        pixels = hashlib.sha256(image.tobytes()).hexdigest()
        small = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        thumb = np.asarray(small, dtype=np.float64)
        coefs = (_DCT @ thumb @ _DCT.T).flatten()
        phash = np.packbits(coefs > np.median(coefs[1:])).tobytes().hex()
        contrast = float(thumb.std())
        white = float((thumb > 240).mean())
        corners = thumb[np.ix_([0, 1, -2, -1], [0, 1, -2, -1])]
        corner_luma = float(np.median(corners))
        diff = np.asarray(small.resize((9, 8)), dtype=np.int16)
        dhash = np.packbits(np.diff(diff, axis=1) > 0).tobytes().hex()
    return dict(
        path=rel,
        kind=kind,
        width=width,
        height=height,
        size=len(raw),
        sha1=hashlib.sha1(raw).hexdigest(),
        sha256=hashlib.sha256(raw).hexdigest(),
        pixels=pixels,
        phash=phash,
        dhash=dhash,
        contrast=round(contrast, 2),
        white_ratio=round(white, 4),
        corner_luma=corner_luma,
        mtime_ns=file.stat().st_mtime_ns,
    )


def inspect(root, out, jobs=4, fresh=False):
    root, out = Path(root).resolve(), Path(out).resolve()
    check(not out.is_relative_to(root), "请把审计输出放在原始数据集外")
    units = lines(root / "processed/index/image_units.jsonl")
    photos = lines(root / "processed/photos.jsonl")
    photo_map = {p["photo_id"]: p for p in photos}
    check(len(photos) == len(photo_map), "实拍编号重复")
    cache = out / "images.jsonl"
    cached = {r["path"]: r for r in lines(cache)} if cache.exists() and not fresh else {}

    def one(u):
        rel = portable(u["path"])
        try:
            file = under(root, rel)
            cached_row = cached.get(rel)
            if (
                cached_row
                and "corner_luma" in cached_row
                and cached_row.get("mtime_ns") == file.stat().st_mtime_ns
                and (cached_row.get("size") == file.stat().st_size and "error" not in cached_row)
            ):
                row = cached_row.copy()
            else:
                row = image_record(root, rel, u["kind"])
            if u["kind"] == "photo":
                p = photo_map[u["unit_id"].removeprefix("photo_")]
                check(p["specimen_id"] == u["specimen_id"], f"{rel} 标本编号不匹配")
                check(portable(p["local"]) == rel, f"{rel} 图片路径不匹配")
                check(p["sha1"] == row["sha1"], f"{rel} 图片哈希不匹配")
            else:
                check(
                    u["kind"] == "render" and rel.split("/")[1] == str(u["specimen_id"]),
                    f"{rel} 渲染目录错误",
                )
            row.update(unit_id=u["unit_id"], specimen_id=u["specimen_id"], kind=u["kind"])
            return row
        except Exception as exc:
            return dict(
                path=rel,
                unit_id=u["unit_id"],
                kind=u["kind"],
                specimen_id=u["specimen_id"],
                error=str(exc),
            )

    rows = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for idx, row in enumerate(pool.map(one, units)):
            rows.append(row)
            if (idx + 1) % 1000 == 0:
                print("checked", idx + 1, "/", len(units), flush=True)
    savel(cache, rows)
    summary = {}
    for kind in ("photo", "render"):
        chosen = [r for r in rows if r["kind"] == kind]
        valid = [r for r in chosen if "error" not in r]
        summary[kind] = dict(
            total=len(chosen),
            decoded=len(valid),
            unique_bytes=len({r["sha256"] for r in valid}),
            unique_pixels=len({r["pixels"] for r in valid}),
            min_edge=min((min(r["width"], r["height"]) for r in valid), default=0),
            low_contrast=sum(r["contrast"] < 5 for r in valid),
            bytes=sum(r["size"] for r in valid),
            top_sizes=Counter(f"{r['width']}x{r['height']}" for r in valid).most_common(8),
        )
    summary["legacy_absolute"] = sum(PureWindowsPath(p["local"]).is_absolute() for p in photos)
    summary["indexed_images_sha256"] = sha256(cache)
    save(out / "image_summary.json", summary)
    print(summary, flush=True)
    errors = [r for r in rows if "error" in r]
    check(not errors, f"损坏或不匹配图片 {len(errors)}，请检查 {cache}。示例 {errors[:2]}")
    check(
        len(rows) == len(set(r["unit_id"] for r in rows)) == len(set(r["path"] for r in rows)),
        "图像索引编号或路径存在重复",
    )
    check(summary["photo"]["decoded"] == len(photos), "实拍图与向量索引数量不一致")
    return rows, summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fresh", action="store_true")
    a = p.parse_args()
    inspect(a.data_root, a.out, fresh=a.fresh)
