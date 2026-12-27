"""Local GPU diagnostics and bounded sampling of whole-device memory."""

from __future__ import annotations

import importlib.metadata as md
import os
import platform
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from fungi import __version__
from fungi.io import check, save, verify_index
from fungi.models.download import check_files


def versions():
    result = dict(
        python=platform.python_version(),
        system=platform.system(),
        arch=platform.machine(),
        fungi=__version__,
    )
    for name in (
        "torch",
        "torchvision",
        "transformers",
        "peft",
        "bitsandbytes",
        "accelerate",
        "numpy",
        "Pillow",
        "safetensors",
        "tokenizers",
        "huggingface-hub",
    ):
        try:
            result[name] = md.version(name)
        except md.PackageNotFoundError:
            result[name] = "MISSING"
    return result


def card_info():
    path = shutil.which("nvidia-smi")
    if not path:
        return []
    try:
        opts = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        out = subprocess.check_output(
            [
                path,
                "--query-gpu=index,name,memory.total,memory.used,driver_version",
                "--format=csv,noheader,nounits",
            ],
            timeout=8,
            text=True,
            **opts,
        )
        return [
            dict(index=int(i), name=name, total_mib=int(total), used_mib=int(used), driver=ver)
            for i, name, total, used, ver in (line.split(", ") for line in out.splitlines() if line)
        ]
    except (ValueError, OSError, subprocess.SubprocessError):
        return []


class Memory:
    def __init__(self, gpu):
        import torch

        self.gpu, self.physical = gpu, gpu
        visible = os.getenv("CUDA_VISIBLE_DEVICES", "")
        if visible and visible.split(",")[gpu].strip().isdigit():
            self.physical = int(visible.split(",")[gpu])
        self.before = self.peak = 0
        self.stopped = threading.Event()
        self.sample()
        self.before = self.peak
        torch.cuda.reset_peak_memory_stats(gpu)
        self.thread = threading.Thread(target=self.record, daemon=True)
        self.thread.start()

    def sample(self):
        for info in card_info():
            if info["index"] == self.physical:
                self.peak = max(self.peak, info["used_mib"])

    def record(self):
        while not self.stopped.wait(1.0):
            self.sample()

    def finish(self):
        import torch

        self.stopped.set()
        self.thread.join(timeout=10)
        self.sample()
        return dict(
            before_card_mib=self.before,
            sampled_card_peak_mib=self.peak,
            torch_peak_allocated_mib=round(torch.cuda.max_memory_allocated(self.gpu) / 1048576, 1),
            torch_peak_reserved_mib=round(torch.cuda.max_memory_reserved(self.gpu) / 1048576, 1),
        )


def doctor(cfg, gpus, out, files=True):
    import bitsandbytes as bnb
    import torch

    from fungi.models.qwen import choose_gpu

    check(sys.version_info[:2] == (3, 11), "已验证的运行时为 Python 3.11 x64")
    report = dict(
        versions=versions(),
        cards=card_info(),
        cuda_build=torch.version.cuda,
        available=torch.cuda.is_available(),
        gpu_count=torch.cuda.device_count(),
        size=cfg["size"],
        tests=[],
        cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES", "all"),
    )
    check(gpus and len(set(gpus)) == len(gpus), "GPU 编号重复或为空")
    for i in gpus:
        dev = choose_gpu(i)
        layer = bnb.nn.Linear4bit(
            64, 64, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4", compress_statistics=True
        ).to(dev)
        x = torch.randn((4, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
        z = layer(x).float().square().mean()
        z.backward()
        check(
            bool(torch.isfinite(z)) and bool(torch.isfinite(x.grad).all()) and x.grad.norm().item() > 0,
            "NF4 反传失败",
        )
        free, total = torch.cuda.mem_get_info(dev)
        report["tests"].append(
            dict(
                index=i,
                name=torch.cuda.get_device_name(dev),
                capability=list(torch.cuda.get_device_capability(dev)),
                bf16=True,
                nf4_forward=True,
                grad_norm=x.grad.float().norm().item(),
                free_mib=round(free / 1048576),
                total_mib=round(total / 1048576),
            )
        )
        del x, z, layer
        torch.cuda.empty_cache()
    if files:
        report["revision"] = check_files(cfg["size"], cfg["model_path"])
        report["verified_files"] = verify_index(cfg["data_dir"])
    report["disk_free_gib"] = round(
        shutil.disk_usage(Path(cfg["data_dir"]).resolve().parent).free / 1024**3, 1
    )
    report["passed"] = True
    save(out, report)
    print(report, flush=True)
    return report
