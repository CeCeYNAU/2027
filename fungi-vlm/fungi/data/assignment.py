"""Identify questionable photo assignments, keeping manual holds separate from search scores."""

from __future__ import annotations

import base64
import html
from pathlib import Path

import numpy as np

from fungi.io import ROOT, atomic, check, savecsv, sha256, under


def verify_holds(photos, decisions):
    by_id = {p["unit_id"]: p for p in photos}
    result = {}
    check(isinstance(decisions, list), "photo_holds 应为照片复核记录列表")
    for row in decisions:
        key = row["id"]
        check(key in by_id and key not in result, f"单图隔离记录不存在或重复 {key}")
        original = by_id[key]
        check(
            original["specimen_id"] == row["specimen"] and original["sha256"] == row["sha256"],
            f"隔离记录与当前图片不匹配，请核对编号与 SHA-256 {key}",
        )
        check(isinstance(row.get("reason"), str) and row["reason"].strip(), f"请记录单图复核依据 {key}")
        result[key] = row
    return result


def cases(photos, sim, groups, spec, holds):
    """Rank all raw photos, excluding the query itself. Similarity alone never edits a label."""
    ids = np.asarray([r["specimen_id"] for r in photos])
    check(sim.shape == (len(ids), len(ids)), "特征矩阵与照片列表不一致")
    found = []
    for i, row in enumerate(photos):
        own = int(ids[i])
        peer = np.flatnonzero(ids == own)
        peer = peer[peer != i]
        if len(peer) < 4 or len(ids) < 6:
            continue
        # Every neighbor in the top 5 must come from the same other specimen.
        order = np.argsort(-sim[i], kind="stable")
        top = order[order != i][:5]
        other = int(ids[top[0]])
        if other == own or not np.all(ids[top] == other):
            continue
        a = float(sim[i, peer].mean())
        b = float(sim[i, ids == other].mean())
        if b - a < 0.04:
            continue
        closest = peer[int(np.argmax(sim[i, peer]))]
        decision = holds.get(row["unit_id"])
        found.append(
            dict(
                id=row["unit_id"],
                specimen=own,
                other=other,
                group=groups[own],
                other_group=groups[other],
                label=spec[own]["scientific"],
                other_label=spec[other]["scientific"],
                name=spec[own]["name_cn"],
                other_name=spec[other]["name_cn"],
                mean_own=round(a, 6),
                mean_other=round(b, 6),
                gap=round(b - a, 6),
                closest_own=photos[closest]["path"],
                query=row["path"],
                closest_other=photos[top[0]]["path"],
                top_five=" | ".join(photos[j]["unit_id"] for j in top),
                status="暂时隔离"
                if decision
                else ("已同组" if groups[own] == groups[other] else "保留待查"),
                reason=decision["reason"] if decision else "",
            )
        )
    return sorted(found, key=lambda r: (-r["gap"], r["id"]))


def write_review(root, audit, photos, sim, groups, spec, holds):
    records = cases(photos, sim, groups, spec, holds)
    savecsv(audit / "photo_assignment.csv", records)
    savecsv(audit / "photo_holds.csv", list(holds.values()), ["id", "specimen", "sha256", "reason"])
    hashes = {r["path"]: r["sha256"] for r in photos}
    esc = html.escape

    def card(path, title, highlight=False):
        f = under(root, path)
        check(sha256(f) == hashes[path], f"复核图像发生变化 {path}")
        data = base64.b64encode(f.read_bytes()).decode("ascii")
        mime = "png" if f.suffix.lower() == ".png" else "jpeg"
        kind = "query" if highlight else "reference"
        return (
            f'<figure class="{kind}"><figcaption>{esc(title)}</figcaption>'
            '<label><input type="checkbox" aria-label="放大或还原原图">'
            f'<img alt="{esc(title)}" src="data:image/{mime};base64,{data}"></label>'
            f"<small>{esc(Path(path).parent.name)} / {esc(f.name)}</small></figure>"
        )

    sections = []
    for r in records:
        reason = r["reason"] or (
            "两者已在同一来源组中，保持同侧。"
            if r["group"] == r["other_group"]
            else "仅作人工核对，未调整原图归属。"
        )
        left = card(r["closest_own"], f"同号参考 · {r['specimen']} {r['name']}")
        mid = card(r["query"], f"待核照片 · {r['specimen']}", True)
        right = card(r["closest_other"], f"异号参考 · {r['other']} {r['other_name']}")
        sections.append(
            f"<article><h2><span>{r['status']}</span> {esc(Path(r['query']).name)}</h2>"
            f'<div class="grid">{left}{mid}{right}</div><p>对同号其余照片的平均相似度 <b>{r["mean_own"]:.3f}</b>，'
            f"对 {r['other']} 号的平均相似度 <b>{r['mean_other']:.3f}</b>，差值 {r['gap']:.3f}。</p>"
            f"<p>{esc(reason)}</p></article>"
        )
    base = (ROOT / "ui/assignment.html").read_text(encoding="utf-8")
    page = (
        base.replace("{total}", str(len(photos)))
        .replace("{flags}", str(len(records)))
        .replace("{cases}", "".join(sections))
    )
    atomic(audit / "单图归属复核.html", page)
    return len(records)
