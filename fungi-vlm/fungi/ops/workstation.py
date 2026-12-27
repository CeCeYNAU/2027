"""Guided Windows launch sequence. The default action checks both GPUs and stops."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from fungi.io import ROOT, check, load_config, read
from fungi.models.download import manifest

CONFIG = "configs/workstation_8b.yaml"
ACTIONS = (
    "check",
    "single",
    "dual",
    "baseline",
    "train",
    "resume",
    "evaluate",
    "final",
    "export",
    "predict",
)


def verified_trials(folder, cfg):
    """Find matching 8B one-card and parallel short runs in the current runs directory."""
    expected = {
        k: v for k, v in cfg.items() if k not in ("profile", "model_path", "output_dir", "data_dir")
    }
    approved = {}
    for file in sorted(Path(folder).glob("*/smoke_report.json")):
        result = read(file)
        if not result.get("passed") or result.get("size") != 8:
            continue
        jobs = result["devices"]
        gpus = sorted(j["gpu"] for j in jobs)
        if gpus not in ([0], [0, 1]):
            continue
        required = 10 if gpus == [0] else 5
        if not all(
            j["passed"]
            and j["within_target"]
            and j.get("budget_probe", {}).get("passed", False)
            and j["budget_probe"]["image_tokens"] == (cfg["pixels"] // 32) ** 2
            and j["budget_probe"]["optimizer_steps"] == 0
            and j["resume"]["same_top1"]
            and j["resume"]["restored_step"] >= required
            and j["verify"]["same_top1"]
            and j["optimizer_steps"] >= required + 2
            for j in jobs
        ):
            continue
        doctor = read(file.parent / "doctor.json")
        if not doctor["passed"] or doctor.get("revision") != manifest(8)["sha"]:
            continue
        if not all(
            read(file.parent / f"gpu_{i}" / "experiment.json")["protocol"].items() >= expected.items()
            for i in gpus
        ):
            continue
        approved["single" if len(gpus) == 1 else "dual"] = file.parent.name
    return approved


def command(action, profile="strict", variant="M1", pixels=640, image=None):
    cfg = load_config(CONFIG)
    cfg.update(profile=profile, pixels=pixels)
    base = Path(cfg["output_dir"])
    run = base / profile / variant
    final = base / profile / (variant + "-full")
    bundle = base / profile / (variant + "-export")
    options = ["--config", CONFIG, "--pixels", str(pixels)]
    if action == "check":
        return ["doctor", *options, "--dual"]
    if action in ("single", "dual"):
        mode = "single" if action == "single" else "parallel-folds"
        return [
            "smoke",
            *options,
            "--mode",
            mode,
            "--steps",
            "10" if action == "single" else "5",
            "--quick",
        ]
    if action == "baseline":
        return ["baseline", "--profile", profile, "--run", str(base / "baseline" / profile)]
    if action in ("train", "resume", "final"):
        trials = verified_trials(base, cfg)
        check(
            set(trials) == {"single", "dual"},
            "请先在工作站用同样的像素预算完成 Single 和 Dual 短测，并检查每卡 21 GiB 显存目标。已通过 "
            + str(trials),
        )
        print("Verified 8B trials", trials, flush=True)
        full = action == "final"
        return [
            "train",
            *options,
            "--profile",
            profile,
            "--variant",
            variant,
            "--run",
            str(final if full else run),
            "--mode",
            "full" if full else "parallel-folds",
            *(["--resume"] if action == "resume" else []),
        ]
    if action == "evaluate":
        return ["evaluate", "--run", str(run), "--out-of-fold"]
    if action == "export":
        return ["export", "--model", str(final / "fold_all"), "--out", str(bundle)]
    if action == "predict":
        check(image is not None and Path(image).is_file(), "单图预测需要用 -Image 指定文件")
        return [
            "predict",
            "--config",
            CONFIG,
            "--model",
            str(bundle),
            "--image",
            str(Path(image).resolve()),
        ]
    raise ValueError(action)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--action", type=str.lower, choices=ACTIONS, default="check")
    p.add_argument("--profile", choices=("strict", "forest", "mixed"), default="strict")
    p.add_argument("--variant", choices=("B1", "M1", "M2"), default="M1")
    p.add_argument("--pixels", type=int, choices=(448, 512, 640), default=640)
    p.add_argument("--image", type=Path)
    args = command(**vars(p.parse_args()))
    print("python -m fungi", *args, flush=True)
    subprocess.run([sys.executable, "-u", "-m", "fungi", *args], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
