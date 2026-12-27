"""Single-machine launcher. Default Windows dual mode runs independent, isolated folds."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

from fungi.io import ROOT, check, read, save


def worker():
    job = json.loads(os.environ.pop("FUNGI_JOB_JSON"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    from fungi.training.engine import train

    if world == 1:
        return train(**job)
    import torch
    import torch.distributed as dist

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(hours=2))
    try:
        job.update(rank=rank, world=world, gpu=rank)
        train(**job)
    finally:
        dist.destroy_process_group()


def _spawn(jobs, ddp=False):
    processes = []
    check(len(jobs) == 1 or not ddp, "DDP 每次运行一折")
    for job in jobs:
        gpu = job["gpu"]
        env = dict(
            os.environ,
            PYTHONUTF8="1",
            PYTHONNOUSERSITE="1",
            OMP_NUM_THREADS="2",
            TOKENIZERS_PARALLELISM="false",
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
        )
        cmd = [sys.executable, "-u"]
        if ddp:
            check(os.name != "nt", "Windows 推荐 parallel-folds。DDP 入口需要 Linux NCCL")
            cmd += ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2"]
        else:
            visible = env.get("CUDA_VISIBLE_DEVICES")
            env["CUDA_VISIBLE_DEVICES"] = visible.split(",")[gpu].strip() if visible else str(gpu)
            env.pop("WORLD_SIZE", None)
            env.pop("LOCAL_RANK", None)
            env.pop("RANK", None)
        env["FUNGI_JOB_JSON"] = json.dumps({**job, "gpu": 0}, ensure_ascii=True)
        proc = subprocess.Popen(cmd + ["-m", "fungi", "_worker"], cwd=ROOT, env=env)
        processes.append((gpu, proc))
    results = [(g, p.wait()) for g, p in processes]
    check(all(not ret for _, ret in results), f"训练子进程未通过 {results}，请检查上面的错误与日志")


def preflight(cfg, gpu_ids, out):
    # End the preflight CUDA context before any model processes allocate memory.
    dst = Path(out).resolve() / "doctor.json"
    env = dict(
        os.environ,
        PYTHONUTF8="1",
        PYTHONNOUSERSITE="1",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        FUNGI_DOCTOR_JSON=json.dumps([cfg, gpu_ids, str(dst)]),
    )
    subprocess.run([sys.executable, "-u", "-m", "fungi", "_doctor"], cwd=ROOT, env=env, check=True)
    check(read(dst)["passed"], "启动前检查未通过")


def smoke(cfg, run, devices, steps, overfit):
    run = Path(run)
    check(not run.exists() or not any(run.iterdir()), f"调试目录已存在 {run}，请换空目录")
    preflight(cfg, devices, run)
    initial = [
        dict(
            cfg=cfg,
            run=str(run / f"gpu_{gpu}"),
            fold="smoke",
            variant="M1",
            gpu=gpu,
            steps=steps,
            overfit=overfit,
        )
        for gpu in devices
    ]
    for phase in ("start", "continue", "verify"):
        _spawn([dict(**j, phase=phase, resume=phase != "start") for j in initial])
    results = []
    for job in initial:
        root = Path(job["run"])
        budget = read(root / "budget_probe.json")
        check(
            budget["passed"] and budget["optimizer_steps"] == 0 and budget["pixels"] == cfg["pixels"],
            "未通过最大图像网格检查",
        )
        a, b, c = [read(root / f"{phase}.json") for phase in ("start", "continue", "verify")]
        check(a["end"] == b["start"] == steps and b["end"] >= steps + 2, "续训步号检查未通过")
        check(b["reload"]["same_top1"] and c["reload"]["same_top1"], "重载检查未通过")
        check(b["optimizer_steps"] == b["end"] == c["reload"]["restored_step"], "优化器步号检查未通过")
        check(
            a["delta"]["head"] > 0 and b["delta"]["lora"] > 0 and b["frozen_probe_unchanged"],
            "训练没有通过权重检查",
        )
        check(not overfit or b["fit_target_met"], "过拟合验证未通过")
        results.append(
            dict(
                gpu=job["gpu"],
                start_pid=a["pid"],
                continue_pid=b["pid"],
                verify_pid=c["pid"],
                initial_fit=a["initial"]["top1"],
                final_fit=b["fit"]["top1"],
                initial_loss=a["initial_loss"],
                final_loss=b["final_loss"],
                budget_probe=budget,
                within_target=all(
                    0 < x["memory"]["sampled_card_peak_mib"] <= cfg["max_vram_mib"] for x in (a, b, c)
                ),
                sampled_mib=max(x["memory"]["sampled_card_peak_mib"] for x in (a, b, c)),
                torch_allocated_mib=max(x["memory"]["torch_peak_allocated_mib"] for x in (a, b, c)),
                resume=b["reload"],
                verify=c["reload"],
                optimizer_steps=b["end"],
                overfit=overfit,
                passed=True,
            )
        )
    save(run / "smoke_report.json", dict(passed=True, size=cfg["size"], devices=results))
    print("Smoke verified", run, results, flush=True)


def experiments(cfg, run, variant, mode, gpu, resume, fold="A"):
    from fungi.evaluation.metrics import aggregate

    run = Path(run)
    dual = mode in {"ddp", "parallel-folds"}
    check(not dual or gpu == 0, "双卡模式从可见卡 0 和 1 启动")
    preflight(cfg, [0, 1] if dual else [gpu], run)
    sides = ["all"] if mode == "full" else [fold] if mode == "one-fold" else ["A", "B"]
    jobs = []
    for j, s in enumerate(sides):
        dest = run / ("fold_" + s.lower())
        restart = bool(resume and (dest / "latest.json").exists())
        if restart and (dest / "train.json").is_file() and (dest / "metrics.json").is_file():
            old = read(dest / "experiment.json")
            from fungi.training.checkpoints import portable_config

            check(
                old["variant"] == variant
                and old["protocol"] == portable_config(cfg)
                and old["manifest_id"]
                == read(Path(cfg["data_dir"]) / (cfg["profile"] + ".json"))["manifest_id"],
                "已完成实验配置不同，不能复用。请另选运行目录",
            )
            print("Already complete", dest)
            continue
        check(restart or not (dest / "experiment.json").exists(), f"请用 --resume 或新建输出目录 {dest}")
        jobs.append(
            dict(
                cfg=cfg,
                run=str(dest),
                fold=s,
                variant=variant,
                gpu=j if mode == "parallel-folds" else gpu,
                resume=restart,
            )
        )
    if mode == "parallel-folds":
        if jobs:
            _spawn(jobs)
    else:
        for job in jobs:
            _spawn([job], ddp=mode == "ddp")
    if len(sides) == 2:
        aggregate(run)
