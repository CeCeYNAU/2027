"""A diagnostic based on four corners only. No classifier or model weights are trained."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from fungi.data.dataset import load_set, open_image
from fungi.evaluation.metrics import classification
from fungi.io import ROOT, check, save, savecsv, under, verify_index


def corners(path):
    """Mean and standard deviation of 4 corner tiles, each 5% of the width and height."""
    im = open_image(path)
    w, h = im.size
    dx, dy = max(1, w // 20), max(1, h // 20)
    values = []
    for x in (0, w - dx):
        for y in (0, h - dy):
            tile = np.asarray(im.crop((x, y, x + dx, y + dy)), dtype=np.float32).reshape(-1, 3)
            values.extend([*tile.mean(0), *tile.std(0)])
    return np.asarray(values, dtype=np.float64)


def score(groups, labels):
    truth, probs, details = [], [], []
    for g, rec in sorted(groups.items()):
        scores = [
            (float(np.linalg.norm(rec["features"] - other["features"])), group)
            for group, other in groups.items()
            if other["side"] != rec["side"]
        ]
        check(scores and all(h != g for _, h in scores), "来源侧错误")
        best = min(d for d, _ in scores)
        ties = [h for d, h in scores if np.isclose(d, best, rtol=1e-10, atol=1e-10)]
        votes = np.zeros(len(labels), dtype=float)
        for h in ties:
            votes[labels.index(groups[h]["label"])] += 1 / len(ties)
        truth.append(rec["label"])
        probs.append(votes)
        details.append(
            dict(
                group=g,
                fold=rec["side"],
                truth=rec["label"],
                nearest_groups=" ".join(map(str, ties)),
                predicted=labels[int(votes.argmax())],
                distance=round(best, 4),
                n_photos=rec["n"],
            )
        )
    report = classification(truth, probs, labels)
    return dict(
        groups=len(truth),
        correct=sum(x["truth"] == x["predicted"] for x in details),
        balanced_chance=1 / len(labels),
        top1=report["top1"],
        macro_f1=report["macro_f1"],
    ), details


def run(folder, out):
    verify_index(folder)
    cache = {}
    summary = {}
    for profile in ("strict", "forest", "mixed"):
        spec = load_set(folder, profile, verify=False)
        grouped = defaultdict(list)
        for r in spec["rows"]:
            if r["side"] not in ("A", "B") or r["kind"] != "photo":
                continue
            if r["id"] not in cache:
                cache[r["id"]] = corners(under(folder, r["path"]))
            grouped[r["group"]].append(r)
        parts = {
            key: dict(
                label=rows[0]["label"],
                side=rows[0]["side"],
                n=len(rows),
                features=np.mean([cache[r["id"]] for r in rows], axis=0),
            )
            for key, rows in grouped.items()
        }
        summary[profile], rows = score(parts, spec["labels"])
        savecsv(Path(out) / (profile + "_corner_predictions.csv"), rows)
        print(profile, summary[profile], flush=True)
    save(Path(out) / "corner_diagnostic.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "artifacts/data")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/audit")
    args = parser.parse_args()
    run(args.data, args.out)
