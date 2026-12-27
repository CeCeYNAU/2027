"""Explicit single GPU / DDP training, verification, inference and scoring."""

from __future__ import annotations

import contextlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F

from fungi.data.dataset import load_set, schedule, split_rows
from fungi.evaluation.metrics import classification, evaluate_fold, records, softmax
from fungi.io import check, digest, read, save, savel, under
from fungi.models.download import manifest
from fungi.models.qwen import Classifier, choose_gpu, trainable
from fungi.ops.runtime import Memory, versions
from fungi.training.checkpoints import (
    frozen_probe,
    latest,
    load_checkpoint,
    portable_config,
    restore_rng,
    rng_state,
    save_checkpoint,
    signature,
)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


class Inputs:
    def __init__(self, model, data_dir, cache=False):
        self.model = model
        self.folder = Path(data_dir)
        self.cache = {} if cache else None
        self.visual, self.total = [], []

    def __call__(self, row):
        if self.cache is not None and row["id"] in self.cache:
            return self.cache[row["id"]]
        x = self.model.encode(under(self.folder, row["path"]))
        self.visual.append(int(x["image_grid_thw"].prod()) // self.model.merge**2)
        self.total.append(int(x["input_ids"].shape[-1]))
        if self.cache is not None:
            self.cache[row["id"]] = x
        return x


def budget_probe(model, cfg):
    """Exercise the largest image grid with neutral pixels and discard every gradient."""
    from PIL import Image

    state = rng_state()
    side = cfg["pixels"]
    try:
        batch = model.encode_pixels(Image.new("RGB", (side, side), (128, 128, 128)))
        count = int(batch["image_grid_thw"].prod()) // model.merge**2
        check(count * (model.patch * model.merge) ** 2 == side**2, "压力检查没有达到像素上限")
        value = model(batch).float().square().mean()
        check(bool(torch.isfinite(value)), "像素上限前向失败")
        value.backward()
        grads = list(trainable(model).values())
        check(all(p.grad is not None for p in grads), "像素上限测试存在缺失梯度")
        norm = torch.nn.utils.clip_grad_norm_(grads, cfg["clip"], error_if_nonfinite=True)
        check(float(norm) > 0, "像素上限测试梯度为零")
        return dict(
            pixels=side,
            image_tokens=count,
            total_tokens=int(batch["input_ids"].shape[1]),
            grad_norm=float(norm),
            synthetic=True,
            optimizer_steps=0,
            passed=True,
        )
    finally:
        model.zero_grad(set_to_none=True)
        restore_rng(state)


@torch.no_grad()
def infer(model, source, rows):
    prior = model.training
    model.eval()
    try:
        predictions = []
        started = time.monotonic()
        for j, row in enumerate(rows, 1):
            predictions.append(model(source(row)))
            if j % 50 == 0 or j == 1 and time.monotonic() - started > 1:
                print(f"infer {j}/{len(rows)} elapsed={time.monotonic() - started:.2f}s", flush=True)
        results = torch.cat(predictions).float().cpu().numpy()
    finally:
        model.train(prior)
    check(np.isfinite(results).all(), "推理结果含非有限值")
    return results


def _verify_probe(model, source, rows, probe):
    actual = infer(model, source, rows)
    saved = np.asarray(probe["logits"], dtype=np.float32)
    check([r["id"] for r in rows] == probe["ids"], "验证图片与原始检查点次序不一致")
    delta = float(np.abs(actual - saved).max())
    same = bool(np.all(actual.argmax(1) == saved.argmax(1)))
    check(
        same and np.allclose(actual, saved, rtol=0.005, atol=0.005),
        f"重载一致性检查失败，最大输出偏差 {delta}",
    )
    return dict(n=len(rows), same_top1=same, max_abs_logit_diff=delta)


def _log(run, record):
    with (Path(run) / "train.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def _optimizer(model, cfg, total):
    parts = [{"params": list(model.head.parameters()), "lr": cfg["head_lr"], "name": "classifier"}]
    if model.use_lora:
        parts.append(dict(params=list(trainable(model.net).values()), lr=cfg["lora_lr"], name="adapter"))
    opt = torch.optim.AdamW(parts, weight_decay=cfg["weight_decay"], fused=False)
    warmup = max(1, math.ceil(total * cfg["warmup_ratio"]))

    def coeff(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return 0.5 * (1 + math.cos(math.pi * progress))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, coeff)


def _snapshot(model):
    return {n: p.detach().cpu().clone() for n, p in trainable(model).items()}


def _delta(model, before):
    after = _snapshot(model)
    return {
        name: max((float((after[k] - before[k]).abs().max()) for k in before if key in k), default=0.0)
        for name, key in (("head", "head."), ("lora", "lora_"))
    }


def train(
    cfg, run, fold, variant, gpu=0, resume=False, phase="train", steps=5, overfit=False, rank=0, world=1
):
    """phase is train, start, continue, or verify. Smoke stages run in distinct processes."""
    smoke = fold == "smoke"
    check(smoke == (phase != "train"), "调试与正式训练入口不匹配")
    check(not (smoke and world > 1), "DDP 正式模式与调试模式不能混用")
    check(cfg["accumulate"] % world == 0, "全局累积量无法均分")
    run = Path(run)
    if rank == 0:
        run.mkdir(parents=True, exist_ok=True)
        if not resume:
            check(
                not (run / "experiment.json").exists(), f"已有运行记录 {run}，请更换目录或使用 --resume"
            )
    if world > 1:
        dist.barrier()
    choose_gpu(gpu)
    seed_all(cfg["seed"])
    profile = "smoke" if smoke else cfg["profile"]
    spec = load_set(cfg["data_dir"], profile)
    fit, extra, evaluation = split_rows(spec, fold, variant)
    labels = spec["labels"]
    accumulation = cfg["accumulate"] // world
    total = (
        (100 if overfit else steps + 2)
        if smoke
        else math.ceil(len(fit) / cfg["accumulate"]) * cfg["epochs"]
    )
    check(1 <= steps <= 98 or not smoke, "调试步数需在 1 到 98 之间")
    base = manifest(cfg["size"])
    meta = dict(
        fold=fold,
        variant=variant,
        profile=profile,
        seed=cfg["seed"],
        labels=labels,
        chinese=spec["chinese"],
        manifest_id=spec["manifest_id"],
        model_id=base["id"],
        revision=base["sha"],
        max_updates=total,
        world=world,
        training_groups=sorted(set(r["group"] for r in fit)),
        heldout_ids=[r["id"] for r in evaluation.get("known", [])],
        protocol=portable_config(cfg),
    )
    order = schedule(fit, extra, cfg["seed"], total * cfg["accumulate"], smoke=smoke)
    meta["sample_stream"] = digest([r["id"] for r in order])
    if resume:
        old = read(run / "experiment.json")
        check(
            signature(old) == signature(meta) and old["sample_stream"] == meta["sample_stream"],
            "续训数据次序或实验配置已变",
        )
    if rank == 0 and not resume:
        save(run / "experiment.json", meta)
        save(run / "environment.json", versions())
        savel(
            run / "schedule.jsonl",
            [
                dict(position=j, id=r["id"], group=r["group"], kind=r["kind"])
                for j, r in enumerate(order)
            ],
        )
    meter = Memory(gpu)
    start_clock = time.monotonic()
    model = Classifier(cfg, len(labels), gpu, variant)
    source = Inputs(model, cfg["data_dir"], cache=smoke)
    if rank == 0:
        save(run / "layers.json", model.layout)
        print(
            f"{phase} {profile}/{fold} {variant} GPU {gpu} {model.layout['nf4_layers']} NF4 layers, "
            f"{model.layout['trainable']:,} trainable, {len(fit)} photos",
            flush=True,
        )
    wrapper = (
        torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[gpu], broadcast_buffers=False, find_unused_parameters=False
        )
        if world > 1
        else model
    )
    opt, lr = _optimizer(model, cfg, total)
    param = list(trainable(model).values())
    seed_all(cfg["seed"] + rank)
    start, reload_test = 0, None
    probe_rows = fit if smoke else fit[: min(3, len(fit))]
    if resume:
        ckpt = latest(run)
        record = load_checkpoint(ckpt, model, meta, opt, lr, rank)
        start = record["step"]
        state_before = rng_state()
        reload_test = _verify_probe(model, source, probe_rows, record["probe"])
        restore_rng(state_before)
        reload_test.update(
            restored_step=start, scheduler_step=lr.last_epoch, restored_optimizer_states=len(opt.state)
        )
        print("resumed", reload_test, flush=True)
    if phase == "verify":
        check(resume and start >= steps + 2, "缺少续训记录")
        result = {"reload": reload_test, "memory": meter.finish(), "pid": os.getpid(), "phase": phase}
        save(run / "verify.json", result)
        return result
    bound = steps if phase == "start" else total
    check(start <= bound, "当前步数已越过计划上限")
    if smoke:
        if phase == "start":
            probe = budget_probe(model, cfg)
            save(run / "budget_probe.json", probe)
            print("Maximum image grid verified", probe, flush=True)
        x0 = infer(model, source, fit)
        check(np.max(np.std(x0, axis=0)) > 1e-5, "换图后输出变化不足")
        before_eval = classification([r["label"] for r in fit], softmax(x0), labels)
        before_loss = float(
            F.cross_entropy(torch.from_numpy(x0), torch.tensor([labels.index(r["label"]) for r in fit]))
        )
    before = _snapshot(model)
    frozen = frozen_probe(model)
    versions0 = {k: p._version for k, p in model.named_parameters() if not p.requires_grad}
    last_acc, step, history = None, start, []
    wrapper.train()
    step_clock = time.monotonic()
    for i in range(start, bound):
        step = i + 1
        opt.zero_grad(set_to_none=True)
        losses = []
        seen = []
        started = time.monotonic()
        for micro in range(accumulation):
            pos = i * cfg["accumulate"] + micro * world + rank
            row = order[pos]
            batch = source(row)
            label = torch.tensor([labels.index(row["label"])], device=model.device0)
            ctx = (
                wrapper.no_sync() if world > 1 and micro + 1 < accumulation else contextlib.nullcontext()
            )
            with ctx:
                logits = wrapper(batch)
                loss = F.cross_entropy(logits, label)
                (loss / accumulation).backward()
            seen.append(row["id"])
            losses.append(loss.detach())
        grad = torch.nn.utils.clip_grad_norm_(param, cfg["clip"], error_if_nonfinite=True)
        check(all(p.grad is not None for p in param), "可训练层梯度缺失")
        if i == start:
            check(
                all(p.grad is None for p in model.parameters() if not p.requires_grad),
                "冻结层意外产生了梯度",
            )
        lr_now = [group["lr"] for group in opt.param_groups]
        opt.step()
        lr.step()
        mean = torch.stack(losses).mean()
        if world > 1:
            dist.all_reduce(mean)
            mean.div_(world)
        mean = float(mean)
        check(math.isfinite(mean), "非有限损失")
        elapsed = time.monotonic() - started
        event = dict(
            step=step,
            loss=mean,
            grad_norm=float(grad),
            lr=lr_now,
            update_sec=round(elapsed, 4),
            photo_per_sec=round(cfg["accumulate"] / max(1e-6, elapsed), 3),
        )
        history.append(event)
        fit_now = smoke and (step == bound or step == steps + 2 or (overfit and step % 5 == 0))
        logits_probe = None
        if fit_now:
            logits_probe = infer(model, source, fit)
            last_acc = classification([r["label"] for r in fit], softmax(logits_probe), labels)["top1"]
            event["fit_top1"] = last_acc
        if rank == 0:
            _log(run, event)
            if step == start + 1 or step % 5 == 0 or fit_now or step == bound:
                print(
                    f"{fold} step {step}/{total} loss={mean:.4f} grad={float(grad):.3f} "
                    f"lr={lr_now[0]:.2g} fit={last_acc if fit_now else '-'}",
                    flush=True,
                )
        stop = bool(
            phase == "continue" and overfit and step >= steps + 2 and fit_now and last_acc >= 15 / 16
        )
        if (
            step == bound
            or stop
            or (smoke and step == steps + 2)
            or (not smoke and step % cfg["checkpoint_every"] == 0)
        ):
            rng = rng_state()
            states = [rng]
            if world > 1:
                states = [None] * world
                dist.all_gather_object(states, rng)
            if rank == 0:
                if logits_probe is None:
                    logits_probe = infer(model, source, probe_rows)
                probe = dict(ids=[r["id"] for r in probe_rows], logits=logits_probe.tolist())
                save_checkpoint(run, model, opt, lr, meta, step, states, probe)
            if world > 1:
                dist.barrier()
        if stop:
            break
    train_sec = time.monotonic() - step_clock
    delta = _delta(model, before)
    if history:
        check(
            delta["head"] > 0 and (delta["lora"] > 0 or not model.use_lora), "训练没有更新应更新的参数"
        )
    check(
        frozen_probe(model) == frozen
        and all(p._version == versions0[n] for n, p in model.named_parameters() if n in versions0),
        "冻结权重发生变化",
    )
    result = dict(
        phase=phase,
        pid=os.getpid(),
        start=start,
        end=step,
        updates=len(history),
        delta=delta,
        frozen_probe_unchanged=True,
        reload=reload_test,
        mean_loss=float(np.mean([x["loss"] for x in history])) if history else None,
        train_sec=round(train_sec, 3),
        optimizer_steps=lr.last_epoch,
        avg_compute_images_sec=round(
            len(history) * cfg["accumulate"] / max(0.00001, sum(e["update_sec"] for e in history)), 3
        ),
    )
    if rank == 0:
        if smoke:
            logits = infer(model, source, fit)
            scores = softmax(logits)
            final = classification([r["label"] for r in fit], scores, labels)
            check_rows = evaluation["check"]
            held = softmax(infer(model, source, check_rows))
            result.update(
                initial=before_eval,
                initial_loss=before_loss,
                fit=final,
                final_loss=float(
                    F.cross_entropy(
                        torch.from_numpy(logits), torch.tensor([labels.index(r["label"]) for r in fit])
                    )
                ),
                same_specimen_check=classification([r["label"] for r in check_rows], held, labels),
                fit_target_met=final["top1"] >= 15 / 16,
            )
            savel(run / f"{phase}_fit.jsonl", records(fit, scores, fold, "fit"))
            savel(run / f"{phase}_check.jsonl", records(check_rows, held, fold, "same_specimen_check"))
        else:
            scores = {}
            for name, rows in evaluation.items():
                print("score", name, len(rows), flush=True)
                scores[name] = (
                    records(rows, softmax(infer(model, source, rows)), fold, name) if rows else []
                )
            summary = evaluate_fold(run, fold, labels, scores, cfg["unknown_far"])
            save(
                run / "calibration.json",
                dict(
                    threshold=summary["threshold"],
                    labels=labels,
                    manifest_id=meta["manifest_id"],
                    step=step,
                ),
            )
            if scores["known"]:
                # Reassign predictions using a seeded permutation; keep the true labels fixed.
                known = scores["known"]
                rng = random.Random(cfg["seed"])
                order = list(range(len(known)))
                rng.shuffle(order)
                swapped = [known[j]["probs"] for j in order]
                result["permuted_images"] = classification([r["truth"] for r in known], swapped, labels)
        result.update(
            max_image_tokens=max(source.visual, default=0), max_sequence=max(source.total, default=0)
        )
    result["memory"] = meter.finish()
    result["within_target"] = 0 < result["memory"]["sampled_card_peak_mib"] <= cfg["max_vram_mib"]
    result["wall_sec"] = round(time.monotonic() - start_clock, 3)
    if rank == 0:
        save(run / f"{phase}.json", result)
        print("completed", phase, step, result["memory"], delta, flush=True)
        if phase == "continue" and overfit:
            check(result["fit_target_met"], "调试集记忆测试未通过，不能放行")
    if world > 1:
        dist.barrier()
    return result
