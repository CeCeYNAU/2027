"""Single-image prediction. A standalone export never needs training samples or optimizer state."""

from __future__ import annotations

import shutil
from pathlib import Path

from fungi.io import check, file_index, read, save, verify_index


def resolve_run(run):
    run = Path(run)
    if (run / "bundle.json").is_file():
        verify_index(run)
        bundle = read(run / "bundle.json")
        return run, bundle["meta"], bundle["step"], bundle["threshold"]
    from fungi.training.checkpoints import latest, signature

    folder = latest(run)
    verify_index(folder)
    state = read(folder / "state.json")
    meta = state["meta"]
    check(signature(meta) == state["signature"], "检查点签名不匹配")
    threshold = None
    if meta["fold"] != "smoke":
        calibration = read(run / "calibration.json")
        check(
            calibration["labels"] == meta["labels"]
            and calibration["step"] == state["step"]
            and calibration["manifest_id"] == meta["manifest_id"],
            "拒识阈值与模型不匹配",
        )
        threshold = calibration["threshold"]
    return folder, meta, state["step"], threshold


def export(run, dest):
    src, meta, step, threshold = resolve_run(run)
    dest = Path(dest)
    check(not dest.exists(), f"导出目录已存在 {dest}")
    dest.mkdir(parents=True)
    for name in ("classifier.safetensors", "adapter_config.json", "adapter_model.safetensors"):
        if (src / name).is_file():
            shutil.copyfile(src / name, dest / name)
    compact = {
        k: v for k, v in meta.items() if k not in ("heldout_ids", "training_groups", "sample_stream")
    }
    save(
        dest / "bundle.json",
        dict(meta=compact, step=step, threshold=threshold, debug_only=meta["fold"] == "smoke"),
    )
    save(dest / "SHA256SUMS.json", file_index(dest))
    verify_index(dest)
    print("Exported", dest, flush=True)


def predict(run, image, cfg, gpu=0):
    import numpy as np
    import torch

    from fungi.evaluation.metrics import softmax
    from fungi.models.download import check_files
    from fungi.models.qwen import Classifier

    folder, meta, step, threshold = resolve_run(run)
    check(cfg["size"] == meta["protocol"]["size"], "基座尺寸不匹配，请使用与训练相同的配置")
    cfg = {**cfg, **meta["protocol"]}
    check(check_files(cfg["size"], cfg["model_path"]) == meta["revision"], "基座模型版本不匹配")
    model = Classifier(cfg, len(meta["labels"]), gpu, meta["variant"])
    model.load_weights(folder)
    model.eval()
    with torch.inference_mode():
        p = softmax(model(model.encode(image)).cpu().numpy())[0]
    ranked = []
    for i in np.argsort(-p, kind="stable")[:3]:
        label = meta["labels"][i]
        ranked.append(dict(scientific=label, name_cn=meta["chinese"].get(label, ""), score=float(p[i])))
    debug = meta["fold"] == "smoke"
    check(debug or threshold is not None, "未找到未知类校准结果")
    accepted = not debug and ranked[0]["score"] >= threshold
    return dict(
        status="仅供调试" if debug else "候选" if accepted else "无法确认",
        prediction=ranked[0] if accepted else None,
        top3=ranked if (debug or accepted) else [],
        threshold=threshold,
        max_score=ranked[0]["score"],
        step=step,
        profile=meta["profile"],
        model=meta["model_id"],
        notice="模型分数仅供研究。不能据此判断可食性或毒性，请勿据此采食。",
    )
