"""Numerical check with real Qwen3-VL image patches and frozen base weights."""

from __future__ import annotations

import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from safetensors import safe_open
from torch.nn import Conv3d
from transformers import AutoProcessor

from fungi.data.dataset import open_image
from fungi.io import ROOT, check, load_config, read, save
from fungi.models.patches import SinglePatchLinear


def main():
    torch.set_num_threads(2)
    cfg = load_config("configs/laptop_2b.yaml")
    p = Path(cfg["model_path"])
    first = read(Path(cfg["data_dir"]) / "smoke.json")["rows"][0]
    im = open_image(Path(cfg["data_dir"]) / first["path"])
    ip = AutoProcessor.from_pretrained(p, local_files_only=True, trust_remote_code=False).image_processor
    ip.size = {"shortest_edge": 128**2, "longest_edge": cfg["pixels"] ** 2}
    feat = ip(images=[im], return_tensors="pt")["pixel_values"].reshape(-1, 3, 2, 16, 16)
    with safe_open(p / "model.safetensors", framework="pt", device="cpu") as f:
        name = "model.visual.patch_embed.proj."
        w = f.get_tensor(name + "weight")
        b = f.get_tensor(name + "bias")
    module = Conv3d(3, w.shape[0], kernel_size=w.shape[2:], stride=w.shape[2:])
    module.load_state_dict({"weight": w, "bias": b})
    module.eval().requires_grad_(False)
    linear = SinglePatchLinear(module)
    x = feat.to(torch.bfloat16).float()
    ref = module(x)
    fp32 = linear(x)
    assert ref.shape == fp32.shape
    peak = float((ref - fp32).abs().max())
    error = float((ref - fp32).norm() / ref.norm())
    check(error < 2e-5, "FP32 卷积与矩阵投影误差异常")
    report = dict(
        id=first["id"],
        kernel=list(w.shape),
        input=list(x.shape),
        fp32_relative=error,
        fp32_max_abs=peak,
        shared_weights=linear.weight is module.weight,
    )
    print(report, flush=True)
    if "--cuda" in sys.argv:
        gpu = linear.to("cuda", torch.bfloat16)
        data = x.to("cuda", torch.bfloat16)
        out = gpu(data).cpu().float()
        rel = float((ref - out).norm() / ref.norm())
        check(rel < 0.005, "GPU BF16 投影与 FP32 参考值偏差异常")
        torch.cuda.synchronize()
        t = perf_counter()
        for _ in range(50):
            gpu(data)
        torch.cuda.synchronize()
        report.update(gpu_bf16_relative=rel, linear_ms=(perf_counter() - t) * 1000 / 50)
        print(report, flush=True)
    save(ROOT / "artifacts/verification/patch.json", report)


if __name__ == "__main__":
    main()
