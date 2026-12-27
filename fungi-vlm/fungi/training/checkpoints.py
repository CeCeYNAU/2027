"""Local, resumable training checkpoints. Only load optimizer state from your own runs."""

from __future__ import annotations

import hashlib
import random
import time
from pathlib import Path

import numpy as np
import torch

from fungi.io import check, digest, file_index, read, save, verify_index
from fungi.models.download import manifest
from fungi.ops.runtime import versions


def rng_state():
    n = np.random.get_state()
    return {
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(),
        "python": random.getstate(),
        "np": [n[0], n[1].tolist(), *n[2:]],
    }


def restore_rng(state):
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"])
    random.setstate(state["python"])
    n = state["np"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), *n[2:]))


def portable_config(cfg):
    return {k: v for k, v in cfg.items() if k not in ("model_path", "data_dir", "output_dir")}


def signature(meta):
    return digest(
        {
            k: meta[k]
            for k in (
                "model_id",
                "revision",
                "variant",
                "manifest_id",
                "labels",
                "fold",
                "protocol",
                "max_updates",
                "world",
            )
        }
    )


def frozen_probe(model):
    """Each frozen tensor contributes representative values; complement full version checking."""
    h = hashlib.sha256()
    samples = []
    for name, p in model.named_parameters():
        if p.requires_grad:
            continue
        h.update((name + str(p.shape) + str(p.dtype)).encode())
        if p.numel():
            value = p.detach().reshape(-1)
            samples.extend((value[:8].float(), value[-8:].float()))
    h.update(torch.cat(samples).cpu().numpy().tobytes())
    return h.hexdigest()


def latest(run):
    name = read(Path(run) / "latest.json")["checkpoint"]
    check(Path(name).name == name and name.startswith("step_"), "检查点路径异常")
    return Path(run) / "checkpoints" / name


def save_checkpoint(run, model, opt, scheduler, meta, step, states, probe=None):
    run = Path(run)
    name = f"step_{step:06d}"
    folder = run / "checkpoints" / name
    check(not folder.exists(), f"检查点已存在 {folder}。请使用 --resume 或新的输出目录")
    tmp = folder.with_name(name + f".writing-{time.time_ns()}")
    tmp.mkdir(parents=True)
    model.save_weights(tmp)
    save(
        tmp / "state.json",
        {
            "step": step,
            "signature": signature(meta),
            "meta": meta,
            "software": versions(),
            "probe": probe,
        },
    )
    torch.save(
        {
            "optimizer": opt.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": states,
            "step": step,
        },
        tmp / "training.pt",
    )
    save(tmp / "SHA256SUMS.json", file_index(tmp))
    tmp.rename(folder)
    save(run / "latest.json", dict(checkpoint=name, step=step))
    return folder


def load_checkpoint(folder, model, meta, opt=None, scheduler=None, rank=0):
    folder = Path(folder)
    verify_index(folder)
    record = read(folder / "state.json")
    check(
        record["signature"] == signature(meta) == signature(record["meta"]),
        "基座、数据、类别顺序、步数或训练配置变化，拒绝恢复",
    )
    check(record["meta"]["revision"] == manifest(model.cfg["size"])["sha"], "基座修订号不匹配")
    model.load_weights(folder)
    if opt is not None:
        state = torch.load(folder / "training.pt", map_location="cpu", weights_only=True)
        check(state["step"] == record["step"], "优化器步数与模型不匹配")
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        check(scheduler.last_epoch == record["step"], "学习率调度器步号异常")
        steps = {int(v["step"]) for v in opt.state.values() if "step" in v}
        check(steps == {record["step"]}, "AdamW 内部步数没有恢复")
        restore_rng(state["rng"][rank])
    return record
