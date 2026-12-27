"""Source inference, conservative splits and reporting utilities. No ML dependency."""

from __future__ import annotations

import hashlib
import itertools
import re
import unicodedata
from collections import Counter, defaultdict

from fungi.io import check

FOREST = "针叶、阔叶林下"
PILOT_IDS = (44, 199, 252, 319)
GROUP_ATTRIBUTES = ("image_folder", "exhibit_number", "query_id")


def norm(key, value):
    x = unicodedata.normalize("NFKC", str(value or "")).strip().casefold()
    if key == "query_id":
        x = re.sub(r"\d+", lambda m: str(int(m.group(0))), x)
    return x


def binomial(name):
    return bool(re.fullmatch(r"[A-Z][a-z-]+ [a-z-]+", name)) and not name.endswith(" sp")


def sources(records, raw, images, links=()):
    """Connected components. Values from different attributes are never compared."""
    parent = {r["specimen_id"]: r["specimen_id"] for r in records}
    check(len(parent) == len(records), "重复标本编号")
    seen, reasons = {}, []

    def root(a):
        while a != parent[a]:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def link(a, b, why, val):
        check(a in parent and b in parent, f"找不到标本 {a} 或 {b}")
        lo, hi = sorted((root(a), root(b)))
        if lo != hi:
            parent[hi] = lo
            reasons.append(dict(a=a, b=b, key=why, value=val))

    def add(a, key, val):
        if val:
            link(a, seen.setdefault((key, val), a), key, val)

    for row in records:
        for key in GROUP_ATTRIBUTES:
            add(row["specimen_id"], key, norm(key, row.get(key)))
    for r in raw:
        add(r["specimen_id"], "raw_sha1", r.get("sha1"))
    for r in images:
        add(r["specimen_id"], "pixel_digest", r["pixels"])
    for a, b in links:
        link(a, b, "confirmed_link", "manual review")
    return {a: root(a) for a in parent}, reasons


def make_split(rows, seed):
    """Minimize group-count, then photo-count imbalance with balanced sides per class."""
    counts = defaultdict(Counter)
    for r in rows:
        counts[r["label"]][r["group"]] += 1

    def tie(x):
        return hashlib.sha256(f"{seed}:{x}".encode()).digest()

    state = {(0, 0): ()}
    for label, cnt in sorted(counts.items()):
        n = len(cnt)
        check(n >= 2, f"类别 {label} 仅有一个来源组")
        if n <= 16:
            choices = sorted(
                [
                    c
                    for k in sorted({n // 2, (n + 1) // 2})
                    for c in itertools.combinations(sorted(cnt), k)
                ],
                key=tie,
            )
        else:
            # For larger cohorts, balance group sizes greedily and allow either side
            # of each class to be assigned to fold A. Avoid exponential enumeration.
            parts, totals = [[], []], [0, 0]
            for group in sorted(cnt, key=lambda x: (-cnt[x], tie(x))):
                j = min(range(2), key=lambda i: (len(parts[i]), totals[i]))
                parts[j].append(group)
                totals[j] += cnt[group]
            choices = [tuple(p) for p in parts]
        nxt = {}
        for (n_groups, n_photos), groups in state.items():
            for choice in choices:
                point = n_groups + len(choice), n_photos + sum(cnt[x] for x in choice)
                nxt.setdefault(point, groups + choice)
        state = nxt
    total = len({r["group"] for r in rows})
    best = min(state, key=lambda x: (abs(2 * x[0] - total), abs(2 * x[1] - len(rows)), tie(x)))
    left = set(state[best])
    return {r["group"]: ("A" if r["group"] in left else "B") for r in rows}


def summarize(rows):
    return dict(
        classes=len({r["label"] for r in rows}),
        groups=len({r["group"] for r in rows}),
        specimens=len({r["specimen"] for r in rows}),
        images=len(rows),
    )


def eligible(rows, minimum=2):
    groups = defaultdict(set)
    for r in rows:
        groups[r["label"]].add(r["group"])
    return [r for r in rows if len(groups[r["label"]]) >= minimum]


def validate(rows, labels):
    """Fail closed on leakage, including all renders, unknowns and smoke images."""
    known = set(labels)
    check(len(known) >= 2 and len(known) == len(labels), "分类表错误")
    ids, paths, owner, group_labels, label_families = set(), set(), {}, {}, {}
    counts = Counter()
    for r in rows:
        uid, path, side, lab = r["id"], r["path"], r["side"], r["label"]
        check(uid not in ids and path not in paths, f"图片重复 {uid}")
        ids.add(uid)
        paths.add(path)
        check(side in {"A", "B", "unknown_val", "unknown_test", "smoke"}, f"无效分组 {side}")
        check(r["kind"] in {"photo", "render"}, f"无效类型 {uid}")
        check(r["kind"] == "photo" or side in ("A", "B"), f"非训练图渲染泄漏 {uid}")
        check((lab in known) == (side in ("A", "B")), f"物种泄漏 {lab}")
        family = "known" if side in ("A", "B") else side
        check(label_families.setdefault(lab, family) == family, f"物种划分冲突 {lab}")
        check(group_labels.setdefault(r["group"], lab) == lab, f"同一来源标签不唯一 {uid}")
        for key in ("specimen", "group", "sha256", "pixels"):
            check(owner.setdefault((key, r[key]), side) == side, f"{key} 跨集合泄漏 {uid}")
        counts[(side, r["kind"])] += 1
    for side in ("A", "B"):
        check(
            {r["label"] for r in rows if r["side"] == side and r["kind"] == "photo"} == known,
            f"{side} 折类别不齐",
        )
    check(
        all(counts[s, "photo"] for s in ("smoke", "unknown_val", "unknown_test")),
        "缺少调试或未知物种样本",
    )
    return dict(
        n=len(rows),
        identities=len(ids),
        cross_group=0,
        cross_sha256=0,
        cross_pixels=0,
        cross_specimen=0,
        unknown_label_overlap=0,
    )
