"""Generate a local side-by-side image review page. No image data leaves the computer."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from urllib.parse import quote

from fungi.io import ROOT, atomic, check, under


def table(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def make_page(audit, data, raw=None):
    audit = Path(audit).resolve()
    media = {}
    flags = {}
    profiles = ("strict", "forest", "mixed")
    for profile in profiles:
        for row in table(audit / (profile + "_manifest.csv")):
            media[row["original"]] = under(data, row["path"])
        for row in table(audit / (profile + "_cross_side_review.csv")):
            key = (row["file_a"], row["file_b"])
            flags.setdefault(key, []).append(profile)
    result = []
    for r in table(audit / "near_duplicates.csv"):
        key = (r["file_a"], r["file_b"])
        if not raw and not all(k in media for k in key):
            continue
        row = {**r, "profiles": flags.get(key, [])}
        for label, k in zip(("a", "b"), key):
            p = media.get(k)
            if p is None:
                p = under(raw, k)
            check(p.is_file(), f"缺少图片 {k}")
            row["url_" + label] = quote(Path(os.path.relpath(p, audit)).as_posix())
        result.append(row)
    base = (ROOT / "ui/review.html").read_text(encoding="utf8")
    payload = json.dumps(result, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    out = audit / ("全部图片复核.html" if raw else "跨组图片复核.html")
    atomic(out, base.replace("/*PAIRS*/", payload))
    print("Review", out, len(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=ROOT / "artifacts/audit")
    parser.add_argument("--data", type=Path, default=ROOT / "artifacts/data")
    parser.add_argument("--data-root", type=Path)
    args = parser.parse_args()
    make_page(args.audit, args.data, args.data_root)
