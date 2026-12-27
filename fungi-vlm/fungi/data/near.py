"""Conservative candidate screening; no sample is removed solely on a pHash."""

from __future__ import annotations

import numpy as np

from fungi.io import check, savecsv


def scan(photos, groups, specimens, units, features, out):
    index = {u["unit_id"]: k for k, u in enumerate(units)}
    check(len(index) == len(units) == len(features), "视觉特征行数不匹配")
    check(np.isfinite(features).all(), "视觉向量含非法数值")
    lengths = np.linalg.norm(features, axis=1)
    check(np.max(np.abs(lengths - 1)) < 0.005, "视觉特征未归一化")
    y = features[[index[r["unit_id"]] for r in photos]]
    sim = y @ y.T
    ph = [int(r["phash"], 16) for r in photos]
    dh = [int(r["dhash"], 16) for r in photos]
    ids = [r["specimen_id"] for r in photos]
    group = [groups[i] for i in ids]
    pairs = []
    for a, row in enumerate(photos):
        for b in range(a):
            if group[a] == group[b]:
                continue
            pa = (ph[a] ^ ph[b]).bit_count()
            da = (dh[a] ^ dh[b]).bit_count()
            score = float(sim[a, b])
            if pa > 6 and score < 0.98:
                continue
            flag = "strong" if (pa <= 4 and da <= 8) or (score >= 0.985 and pa <= 10) else "review"
            pairs.append(
                dict(
                    flag=flag,
                    specimen_a=ids[a],
                    specimen_b=ids[b],
                    group_a=group[a],
                    group_b=group[b],
                    species_a=specimens[ids[a]]["scientific"],
                    species_b=specimens[ids[b]]["scientific"],
                    phash_distance=pa,
                    dhash_distance=da,
                    cosine=round(score, 6),
                    file_a=row["path"],
                    file_b=photos[b]["path"],
                )
            )
    pairs.sort(key=lambda r: (r["flag"] != "strong", -r["cosine"], r["phash_distance"]))
    savecsv(
        out / "near_duplicates.csv",
        pairs,
        [
            "flag",
            "specimen_a",
            "specimen_b",
            "group_a",
            "group_b",
            "species_a",
            "species_b",
            "phash_distance",
            "dhash_distance",
            "cosine",
            "file_a",
            "file_b",
        ],
    )
    return pairs, sim
