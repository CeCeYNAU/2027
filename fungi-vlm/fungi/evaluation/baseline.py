"""Use a read-only, local BioCLIP 2 matrix. Gallery is built independently per training fold."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fungi.data.dataset import load_set, split_rows
from fungi.evaluation.metrics import aggregate, evaluate_fold, records, softmax
from fungi.io import check, read, save


def _unit(f):
    norm = np.linalg.norm(f, axis=-1, keepdims=True)
    check((norm > 1e-8).all(), "发现空向量")
    return f / norm


def run_baseline(data_dir, profile, out, target=0.1, seed=20261227):
    data_dir, out = Path(data_dir), Path(out)
    spec = load_set(data_dir, profile, verify=False)
    labels = spec["labels"]
    ids = read(data_dir / "feature_ids.json")
    features = np.load(data_dir / "bioclip.npy", allow_pickle=False)
    idx = {name: i for i, name in enumerate(ids)}
    check(len(ids) == len(idx) == len(features) and np.isfinite(features).all(), "向量表对齐失败")

    def images(rows):
        return _unit(features[[idx[r["id"]] for r in rows]].astype(np.float64))

    result = {}
    for kind in ("nearest", "prototype"):
        for fold in ("A", "B"):
            dst = out / kind / ("fold_" + fold.lower())
            train, _, queries = split_rows(spec, fold, "B1")
            gallery = images(train)
            class_ids, prototypes = [], []
            for label in labels:
                pick = [j for j, r in enumerate(train) if r["label"] == label]
                class_ids.append(pick)
                sets = sorted({train[i]["group"] for i in pick})
                group_features = [
                    _unit(gallery[[j for j in pick if train[j]["group"] == g]].mean(0)) for g in sets
                ]
                prototypes.append(_unit(np.mean(group_features, axis=0)))
            scores = {}
            for name, rows in queries.items():
                check(not set(r["group"] for r in rows) & {r["group"] for r in train}, "检索库泄漏")
                q = images(rows)
                if kind == "nearest":
                    sim = q @ gallery.T
                    sim = np.stack([sim[:, sel].max(1) for sel in class_ids], axis=1)
                else:
                    sim = q @ np.array(prototypes).T
                scores[name] = records(rows, softmax(10 * sim), fold, name)
            save(
                dst / "experiment.json",
                dict(
                    fold=fold,
                    labels=labels,
                    seed=seed,
                    profile=profile,
                    model_id="imageomics/bioclip-2",
                    manifest_id=spec["manifest_id"],
                    variant="B0-" + kind,
                    training_groups=sorted({r["group"] for r in train}),
                    protocol={"scale": 10, "metric": "cosine"},
                    heldout_ids=[r["id"] for r in queries["known"]],
                ),
            )
            evaluate_fold(dst, fold, labels, scores, target)
        result[kind] = aggregate(out / kind)
    return result
