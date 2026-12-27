"""Portable browser for comparing the original photos and six rendered angles by specimen."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from urllib.parse import quote

from fungi.io import ROOT, atomic, read, under


def catalog(audit, data, template=None):
    audit = Path(audit).resolve()
    data = Path(data).resolve()
    if template is None:
        template = ROOT / "ui/catalog.html"
    with (audit / "specimens.csv").open(encoding="utf-8-sig", newline="") as f:
        all_ids = {int(r["specimen"]): r for r in csv.DictReader(f)}
    payload = {}
    for profile in ("strict", "forest", "mixed"):
        spec = read(data / (profile + ".json"))
        items = {}
        for r in spec["rows"]:
            if r["side"] not in {"A", "B"}:
                continue
            key = r["specimen"]
            note = all_ids[key]
            item = items.setdefault(
                key,
                dict(
                    id=key,
                    group=r["group"],
                    label=r["label"],
                    name=spec["chinese"][r["label"]],
                    habitat=note["habitat"],
                    side=r["side"],
                    match=note["name_consistent"],
                    photos=[],
                    renders={},
                ),
            )
            path = quote(Path(os.path.relpath(under(data, r["path"]), audit)).as_posix())
            if r["kind"] == "photo":
                item["photos"].append(path)
            else:
                item["renders"][r["id"].rsplit("_", 1)[-1]] = path
        payload[profile] = dict(
            stats=spec["stats"]["known"],
            renders=spec["stats"]["render"],
            rows=sorted(items.values(), key=lambda r: (r["label"], r["side"], r["id"])),
        )
    out = audit / "实拍与三维对照.html"
    contents = template.read_text(encoding="utf8")
    atomic(
        out,
        contents.replace(
            "/*SPECIMEN_DATA*/",
            json.dumps(payload, separators=(",", ":"), ensure_ascii=False).replace("<", r"\u003c"),
        ),
    )
    print("Catalog", out)


if __name__ == "__main__":
    catalog(ROOT / "artifacts/audit", ROOT / "artifacts/data")
