"""Portable data and deterministic per-update sampling for the classifier."""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps

from fungi.data.grouping import validate
from fungi.io import check, digest, read, sha256, under


def open_image(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def load_set(folder, profile="strict", verify=True):
    folder = Path(folder)
    check(profile in {"strict", "forest", "mixed", "smoke"}, "无效的数据方案")
    spec = read(folder / (profile + ".json"))
    if profile != "smoke":
        check(spec["profile"] == profile, "数据子集名称不匹配")
        validate(spec["rows"] + read(folder / "smoke.json")["rows"], spec["labels"])
        check(spec["manifest_id"] == digest(spec["rows"]), "样本清单已更改")
    else:
        check(
            len(spec["labels"]) == 4
            and len(spec["rows"]) == 24
            and set(spec["labels"]) == {r["label"] for r in spec["rows"]},
            "调试类别或样本数错误",
        )
        for field in ("id", "path", "sha256", "pixels"):
            check(len({r[field] for r in spec["rows"]}) == len(spec["rows"]), f"调试图片重复 {field}")
        check(
            all(r["kind"] == "photo" and r["side"] == "smoke" for r in spec["rows"]),
            "调试集混入其他图像",
        )
        for name in spec["labels"]:
            for key, n in (("fit", 4), ("check", 2)):
                check(
                    sum(r["use"] == key and r["label"] == name for r in spec["rows"]) == n,
                    "调试集的样本数不符",
                )
        spec["manifest_id"] = digest(spec["rows"])
    if verify:
        for row in spec["rows"]:
            p = under(folder, row["path"])
            check(p.is_file() and sha256(p) == row["sha256"], f"图片校验失败 {row['id']}")
    return spec


def split_rows(spec, fold, variant):
    check(variant in ("B1", "M1", "M2"), "实验必须为 B1、M1 或 M2")
    check(fold in ("A", "B", "all", "smoke"), "无效折号")
    rows = spec["rows"]
    if fold == "smoke":
        fit = [r for r in rows if r["use"] == "fit"]
        return fit, [], {k: [r for r in rows if r["use"] == k] for k in ("fit", "check")}
    train_sides = {"A", "B"} if fold == "all" else {fold}
    fit = [r for r in rows if r["kind"] == "photo" and r["side"] in train_sides]
    extra = [r for r in rows if r["kind"] == "render" and r["side"] in train_sides and variant == "M2"]
    evals = {
        "known": [r for r in rows if r["kind"] == "photo" and r["side"] in ({"A", "B"} - train_sides)],
        "unknown_val": [r for r in rows if r["side"] == "unknown_val"],
        "unknown_test": [r for r in rows if r["side"] == "unknown_test" and fold != "all"],
    }
    train_groups = {r["group"] for r in fit}
    check(all(r["group"] in train_groups for r in extra), "渲染样本来源未在训练集")
    check(
        not train_groups.intersection(r["group"] for v in evals.values() for r in v),
        "评估侧与训练来源重叠",
    )
    return fit, extra, evals


def schedule(fit, extra, seed, count, smoke=False):
    """Fixed random stream indexed by optimizer step. A resume uses the same global sequence."""
    rng = random.Random(seed)
    if smoke:
        order = []
        while len(order) < count:
            block = list(fit)
            rng.shuffle(block)
            order.extend(block)
        return order[:count]
    pools, renders = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for r in fit:
        pools[r["label"]][r["group"]].append(r)
    for r in extra:
        renders[r["group"]].append(r)
    classes, rotation, buffers, queue = sorted(pools.keys()), {}, {}, []
    result = []
    while len(result) < count:
        if not queue:
            queue = classes.copy()
            rng.shuffle(queue)
        label = queue.pop()
        if not rotation.get(label):
            rotation[label] = sorted(pools[label].keys())
            rng.shuffle(rotation[label])
        group = rotation[label].pop()
        use_render = bool(renders.get(group)) and len(result) % 4 == 3
        key = group, use_render
        if not buffers.get(key):
            buffers[key] = list(renders[group] if use_render else pools[label][group])
            rng.shuffle(buffers[key])
        result.append(buffers[key].pop())
    return result
