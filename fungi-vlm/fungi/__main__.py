"""Run with Python 3.11 in the extracted project root."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from fungi.io import ROOT, load_config, save, verify_index

LAPTOP = "configs/laptop_2b.yaml"
WORKSTATION = "configs/workstation_8b.yaml"
PROFILES = ("strict", "forest", "mixed")


def parser():
    cli = argparse.ArgumentParser(prog="python -m fungi", description="野生菌图文分类与数据核验工具")
    verbs = cli.add_subparsers(dest="command", required=True)

    def configured(verb, default, desc):
        p = verbs.add_parser(verb, help=desc)
        p.add_argument("--config", default=default)
        p.add_argument("--pixels", type=int, choices=(256, 320, 384, 448, 512, 640, 768))
        p.add_argument("--gpu", type=int, default=0)
        return p

    p = verbs.add_parser("prepare", help="从原始项目导出数据、分组清单和审计结果")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out", type=Path, default=ROOT / "artifacts/data")
    p.add_argument("--audit", type=Path, default=ROOT / "artifacts/audit")
    p.add_argument("--seed", type=int, default=20261227)
    p.add_argument("--review", type=Path)
    p.add_argument("--fresh", action="store_true", help="重新完整解码所有图像")
    p = verbs.add_parser("verify", help="验证目录内 SHA-256 清单")
    p.add_argument("--dir", type=Path, default=ROOT / "artifacts/data")
    p = configured("doctor", LAPTOP, "检查 CUDA、NF4、模型与数据完整性")
    p.add_argument("--dual", action="store_true")
    p.add_argument("--skip-files", action="store_true")
    p.add_argument("--out", type=Path)
    p = configured("smoke", LAPTOP, "隔离调试类的训练、退出、续训和重载测试")
    p.add_argument("--mode", choices=("single", "parallel-folds"), default="single")
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--verify-resume", action="store_true", help="始终检查断点恢复，保留参数方便脚本使用")
    p.add_argument("--quick", action="store_true", help="只验证更新和续训，不跑记忆测试")
    p.add_argument("--run", type=Path)
    p = configured("train", WORKSTATION, "显式启动工作站正式训练")
    p.add_argument(
        "--mode",
        choices=("parallel-folds", "serial-folds", "one-fold", "full", "ddp"),
        default="parallel-folds",
    )
    p.add_argument("--variant", choices=("B1", "M1", "M2"), default="M1")
    p.add_argument("--profile", choices=PROFILES)
    p.add_argument("--fold", choices=("A", "B"), default="A")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p = verbs.add_parser("baseline", help="使用本地 BioCLIP 2 向量做两折对照")
    p.add_argument(
        "--data-dir", type=Path, default=Path(os.getenv("FUNGI_DATA", str(ROOT / "artifacts/data")))
    )
    p.add_argument("--profile", choices=PROFILES, default="strict")
    p.add_argument("--run", type=Path)
    p = verbs.add_parser("evaluate", help="验证两折完整性、生成指标与混淆矩阵")
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--out-of-fold", action="store_true", help="合并两折各自留出预测")
    p = configured("predict", WORKSTATION, "从一个折或导出的适配器目录预测单图")
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--image", required=True, type=Path)
    p.add_argument("--out", type=Path)
    p = verbs.add_parser("export", help="导出不含优化器和原始图片的预测权重")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = verbs.add_parser("package", help="在笔记本通过验证后打包")
    p.add_argument("--smoke-run", type=Path, required=True)
    p.add_argument("--out", type=Path, default=ROOT / "release")
    p.add_argument("--verify-relocation", action="store_true")
    p.add_argument("--rehearsal", type=Path, help="新建或复用的离线演练目录")
    p.add_argument("--only-rehearse", action="store_true", help="只做移植验证，不发布工作站包")
    return cli


def main():
    import sys

    if sys.argv[1:] == ["_doctor"]:
        from fungi.ops.runtime import doctor

        return doctor(*json.loads(os.environ.pop("FUNGI_DOCTOR_JSON")))
    if sys.argv[1:] == ["_worker"]:
        from fungi.training.launch import worker

        return worker()
    a = parser().parse_args()
    if hasattr(a, "config"):
        cfg = load_config(a.config)
        if getattr(a, "pixels", None):
            cfg["pixels"] = a.pixels
        if getattr(a, "profile", None):
            cfg["profile"] = a.profile
    if a.command == "prepare":
        from fungi.data.prepare import prepare

        return prepare(a.data_root, a.out, a.audit, a.seed, a.fresh, a.review)
    if a.command == "verify":
        print("SHA-256 OK", verify_index(a.dir), flush=True)
    elif a.command == "doctor":
        from fungi.ops.runtime import doctor

        doctor(
            cfg,
            [0, 1] if a.dual else [a.gpu],
            a.out or Path(cfg["output_dir"]) / "doctor.json",
            not a.skip_files,
        )
    elif a.command == "smoke":
        from fungi.training.launch import smoke

        folder = a.run or Path(cfg["output_dir"]) / datetime.now().strftime("smoke-%Y%m%d-%H%M%S")
        smoke(
            cfg,
            folder.resolve(),
            [0, 1] if a.mode == "parallel-folds" else [a.gpu],
            a.steps,
            not a.quick,
        )
    elif a.command == "train":
        from fungi.training.launch import experiments

        experiments(cfg, a.run.resolve(), a.variant, a.mode, a.gpu, a.resume, a.fold)
    elif a.command == "baseline":
        from fungi.evaluation.baseline import run_baseline

        verify_index(a.data_dir)
        run_baseline(a.data_dir, a.profile, a.run or ROOT / "runs" / "baseline" / a.profile)
    elif a.command == "evaluate":
        from fungi.evaluation.metrics import aggregate

        aggregate(a.run)
    elif a.command == "predict":
        from fungi.models.predict import predict

        pred = predict(a.model, a.image.resolve(), cfg, a.gpu)
        print(json.dumps(pred, ensure_ascii=False, indent=2))
        if a.out:
            save(a.out, pred)
    elif a.command == "export":
        from fungi.models.predict import export

        export(a.model, a.out)
    elif a.command == "package":
        from fungi.ops.package import package

        package(a.smoke_run, a.out, a.verify_relocation, a.rehearsal, a.only_rehearse)


if __name__ == "__main__":
    main()
