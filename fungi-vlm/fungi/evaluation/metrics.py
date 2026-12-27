"""Closed-set metrics and open-set rejection. Never tune a threshold on the test set."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from fungi.io import atomic, check, lines, read, save, savecsv, savel


def softmax(logits):
    a = np.asarray(logits, dtype=np.float64)
    check(a.ndim == 2 and a.shape[1] > 1 and np.isfinite(a).all(), "无效分类输出")
    x = np.exp(a - a.max(axis=1, keepdims=True))
    return x / x.sum(axis=1, keepdims=True)


def calibrate(unknown_val, target=0.10):
    """Smallest empirical threshold allowing at most floor(target*n) accepts, ties rejected."""
    check(0 <= target < 1 and len(unknown_val) > 0, "阈值需使用非空未知验证集，目标须在 [0,1)")
    confidence = np.asarray(unknown_val, dtype=np.float64).max(axis=1)
    check(np.isfinite(confidence).all(), "分数包含 NaN/Inf")
    cut = sorted(confidence, reverse=True)[int(target * len(confidence))]
    return float(np.nextafter(cut, np.inf))


def classification(true, probs, labels):
    check(len(true) == len(probs) and len(true) > 0, "预测数与真值数不同或为空")
    n = len(labels)
    check(len(set(labels)) == n, "类别表重复")
    arr = np.asarray(probs, dtype=np.float64)
    check(arr.shape == (len(true), n) and np.isfinite(arr).all(), "分类分数维度错误")
    check(np.allclose(arr.sum(axis=1), 1, atol=1e-5) and (arr >= 0).all(), "无效的类别概率")
    y = np.array([labels.index(v) for v in true])
    order = np.argsort(-arr, axis=1, kind="stable")
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (y, order[:, 0]), 1)
    correct = np.diag(cm)
    support, predicted = cm.sum(1), cm.sum(0)
    f1 = 2 * correct / np.maximum(1, support + predicted)
    per = [
        dict(
            scientific=label,
            n=int(support[j]),
            precision=float(correct[j] / max(1, predicted[j])),
            recall=float(correct[j] / max(1, support[j])),
            f1=float(f1[j]),
        )
        for j, label in enumerate(labels)
    ]
    return dict(
        n=len(true),
        macro_f1=float(f1.mean()),
        top1=float((order[:, 0] == y).mean()),
        top3=float((order[:, : min(3, n)] == y[:, None]).any(axis=1).mean()),
        confusion=cm.tolist(),
        per_class=per,
    )


def grouping(predictions):
    rows = defaultdict(list)
    for p in predictions:
        rows[p["group"]].append(p)
    pooled = []
    for group, sub in sorted(rows.items()):
        check(
            len({x["truth"] for x in sub}) == 1 and len({x["fold"] for x in sub}) == 1,
            "来源组预测不一致或跨折重复",
        )
        pooled.append(
            dict(
                group=group,
                truth=sub[0]["truth"],
                fold=sub[0]["fold"],
                count=len(sub),
                probs=np.mean([p["probs"] for p in sub], axis=0).tolist(),
            )
        )
    return pooled


def closed(rows, names):
    return classification([r["truth"] for r in rows], [r["probs"] for r in rows], names)


def decisions(rows, names, thresholds, is_known):
    if not rows:
        return {}
    accepted, right = 0, 0
    for p in rows:
        prob = p["probs"]
        take = max(prob) >= thresholds[p["fold"]]
        accepted += int(take)
        if is_known and take:
            right += int(names[int(np.argmax(prob))] == p["truth"])
    ret = dict(n=len(rows), accepted=accepted)
    if is_known:
        ret.update(
            false_reject=1 - accepted / len(rows),
            coverage=accepted / len(rows),
            accuracy_if_accepted=right / accepted if accepted else None,
        )
    else:
        ret["false_accept"] = accepted / len(rows)
    return ret


def records(rows, probs, fold, split):
    check(len(rows) == len(probs), "样本与预测错位")
    return [
        dict(
            id=r["id"],
            specimen=r["specimen"],
            group=r["group"],
            truth=r["label"],
            fold=fold,
            split=split,
            probs=list(map(float, p)),
        )
        for r, p in zip(rows, probs)
    ]


def validate_predictions(scores, labels, fold):
    check(set(scores) == {"known", "unknown_val", "unknown_test"}, "评测集合不完整")
    check(
        bool(scores["unknown_val"])
        and (fold == "all" or bool(scores["known"]) and bool(scores["unknown_test"])),
        "评测记录为空",
    )
    seen, groups, classes, specimens = set(), {}, {}, {}
    for split, rows in scores.items():
        if not rows:
            continue
        probs = np.asarray([r["probs"] for r in rows], dtype=np.float64)
        check(
            probs.shape == (len(rows), len(labels))
            and np.isfinite(probs).all()
            and (probs >= 0).all()
            and np.allclose(probs.sum(axis=1), 1, atol=1e-6),
            "分类分数非法",
        )
        for row in rows:
            check(row["fold"] == fold and row["split"] == split, "预测集或折号不匹配")
            check(row["id"] not in seen, "重复预测")
            seen.add(row["id"])
            lab = row["truth"]
            check(
                (lab in labels) == (split == "known") and classes.setdefault(lab, split) == split,
                "物种跨集合泄漏",
            )
            check(
                groups.setdefault(row["group"], (split, lab)) == (split, lab), "评测来源跨集合或标签冲突"
            )
            check(
                specimens.setdefault(row["specimen"], row["group"]) == row["group"],
                "同一标本拥有多个来源",
            )


def evaluate_fold(out, fold, labels, scores, target):
    """scores maps known / unknown_val / unknown_test to records with probability vectors."""
    out = Path(out)
    validate_predictions(scores, labels, fold)
    valid = scores["unknown_val"]
    threshold = calibrate([r["probs"] for r in valid], target)
    summary = dict(
        fold=fold,
        labels=labels,
        threshold=threshold,
        target_unknown_far=target,
        calibration_unit="photo",
        calibrated_on="unknown_val",
    )
    for key, rows in scores.items():
        if not rows:
            continue
        savel(out / f"{key}.jsonl", rows)
        summary[key] = decisions(rows, labels, {fold: threshold}, key == "known")
    if scores["known"]:
        summary["photo"] = closed(scores["known"], labels)
        summary["group"] = closed(grouping(scores["known"]), labels)
    save(out / "metrics.json", summary)
    return summary


def _tables(out, name, report, labels):
    savecsv(out / f"{name}_per_class.csv", report["per_class"])
    savecsv(
        out / f"{name}_confusion.csv",
        [
            {"actual/predicted": label, **dict(zip(labels, row))}
            for label, row in zip(labels, report["confusion"])
        ],
    )


def aggregate(run):
    """Use each known photo exactly once. Identical unknown test photos are not independent repeats."""
    run = Path(run)
    fold_dirs = [run / "fold_a", run / "fold_b"]
    configs = [read(d / "experiment.json") for d in fold_dirs]
    for key in ("manifest_id", "labels", "variant", "model_id", "profile", "seed", "protocol"):
        check(configs[0][key] == configs[1][key], f"两折配置不同 {key}")
    labels = configs[0]["labels"]
    thresholds, known, test, expected = {}, [], {}, set()
    common = {}
    for fold, d, cfg in zip(("A", "B"), fold_dirs, configs):
        check(cfg["fold"] == fold, "折编号错误")
        m = read(d / "metrics.json")
        check(m["labels"] == labels and m["fold"] == fold, "类别或折号不同")
        thresholds[fold] = m["threshold"]
        rows = lines(d / "known.jsonl")
        check(all(p["fold"] == fold and p["split"] == "known" for p in rows), "预测清单标签错误")
        check(set(p["id"] for p in rows) == set(cfg["heldout_ids"]), "留出集不完整")
        check(not {p["group"] for p in rows}.intersection(cfg["training_groups"]), "训练与评测组重叠")
        check(
            set(cfg["training_groups"])
            == {p["group"] for p in lines(fold_dirs[1 if fold == "A" else 0] / "known.jsonl")},
            "两折来源组不能相互验证",
        )
        expected.update(cfg["heldout_ids"])
        known.extend(rows)
        unknowns = lines(d / "unknown_test.jsonl")
        valid = lines(d / "unknown_val.jsonl")
        partitions = {"known": rows, "unknown_val": valid, "unknown_test": unknowns}
        validate_predictions(partitions, labels, fold)
        for key in ("unknown_val", "unknown_test"):
            part = partitions[key]
            check(m[key]["n"] == len(part), "未知集记录缺失")
            actual = {(x["id"], x["specimen"], x["group"], x["truth"]) for x in part}
            check(common.setdefault(key, actual) == actual, "两折使用的未知集不同")
            check(not set(cfg["training_groups"]).intersection(r["group"] for r in part), "未知集泄漏")
        estimated = calibrate([r["probs"] for r in valid], m["target_unknown_far"])
        check(
            estimated == m["threshold"] and m["calibrated_on"] == "unknown_val",
            "拒识阈值不能由未知验证集复现",
        )
        test[fold] = decisions(unknowns, labels, thresholds, False)
    check(len(known) == len(expected) == len(set(p["id"] for p in known)), "重复或遗漏留出图")
    groups = grouping(known)
    report = dict(
        labels=labels,
        variant=configs[0]["variant"],
        profile=configs[0]["profile"],
        manifest_id=configs[0]["manifest_id"],
        model_id=configs[0]["model_id"],
        photo=closed(known, labels),
        group=closed(groups, labels),
        thresholds=thresholds,
        selective_photo=decisions(known, labels, thresholds, True),
        unknown_test_by_fold=test,
        unknown_far_mean=float(np.mean([x["false_accept"] for x in test.values()])),
    )
    for kind in ("photo", "group"):
        _tables(run, kind, report[kind], labels)
    save(run / "results.json", report)
    savel(run / "oof.jsonl", known)
    savel(run / "group_oof.jsonl", groups)
    savecsv(
        run / "oof.csv",
        [
            dict(
                id=r["id"],
                group=r["group"],
                fold=r["fold"],
                truth=r["truth"],
                top1=labels[int(np.argmax(r["probs"]))],
                score=max(r["probs"]),
                accepted=max(r["probs"]) >= thresholds[r["fold"]],
            )
            for r in known
        ],
    )
    atomic(
        run / "results.md",
        f"""# 跨来源评测 · {report["variant"]} / {report["profile"]}

每个已知类样本仅统计未见过其来源组的模型给出的预测。先平均同组类别分数，再计算组级指标。

| 单位 | 数量 | Macro-F1 | Top-1 | Top-3 |
|---|---:|---:|---:|---:|
"""
        + "".join(
            f"| {k} | {r['n']} | {r['macro_f1']:.4f} | {r['top1']:.2%} | {r['top3']:.2%} |\n"
            for k, r in [("来源组", report["group"]), ("单图", report["photo"])]
        )
        + f"\n已知类单图覆盖率 {report['selective_photo']['coverage']:.2%}。"
        f"未知测试照片两折平均误接收率 {report['unknown_far_mean']:.2%}。"
        "两折共享同一批未知照片，不能把它们计成两倍独立样本。分数仅供研究，不用于采食判断。\n",
    )
    print("OOF", run, {k: report["group"][k] for k in ["n", "top1", "top3", "macro_f1"]})
    return report
