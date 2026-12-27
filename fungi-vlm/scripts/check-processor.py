"""CPU-only input contract check across every image in the portable training bundle."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoConfig, AutoProcessor

from fungi.data.dataset import open_image
from fungi.io import ROOT, check, load_config, read, save, under, verify_index
from fungi.models.download import manifest
from fungi.models.qwen import Classifier


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/workstation_8b.yaml")
    p.add_argument("--pixels", type=int, choices=(256, 320, 384, 448, 512, 640))
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cfg = load_config(args.config)
    if args.pixels:
        cfg["pixels"] = args.pixels
    path = Path(cfg["model_path"])
    base = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    processor = AutoProcessor.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_fast=True
    )
    ip = processor.image_processor
    ip.size = {"shortest_edge": 128**2, "longest_edge": cfg["pixels"] ** 2}
    ip.min_pixels = 128**2
    ip.max_pixels = cfg["pixels"] ** 2
    msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": cfg["prompt"]}]}]
    text = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    task = SimpleNamespace(
        processor=processor,
        text=text,
        budget=ip.max_pixels,
        merge=base.vision_config.spatial_merge_size,
        patch=base.vision_config.patch_size,
        cfg=cfg,
        image_id=base.image_token_id,
    )
    root = Path(cfg["data_dir"])
    verify_index(root)
    media = [under(root, name) for name in read(root / "SHA256SUMS.json") if name.startswith("media/")]
    check(bool(media), "没有图像文件")
    pairs = Counter()
    for i, file in enumerate(media, 1):
        data = Classifier.encode_pixels(task, open_image(file))
        check(torch.isfinite(data["pixel_values"]).all(), "Non-finite pixels")
        pairs[
            (int(data["image_grid_thw"].prod()) // task.merge**2, int(data["input_ids"].shape[1]))
        ] += 1
        if i % 250 == 0:
            print(i, "/", len(media), flush=True)
    check(not torch.cuda.is_initialized(), "图文处理不需要初始化 GPU")
    report = dict(
        files=len(media),
        size=cfg["size"],
        revision=manifest(cfg["size"])["sha"],
        cpu_preprocessing_only=True,
        passed=True,
        max_image_tokens=max(q[0] for q in pairs),
        max_length=max(q[1] for q in pairs),
        buckets=[dict(visual=k[0], total=k[1], images=v) for k, v in sorted(pairs.items())],
        max_tokens=cfg["max_tokens"],
        pixels=cfg["pixels"],
        no_truncation=True,
    )
    save(args.out or ROOT / "artifacts/verification" / f"processor-{cfg['size']}b.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
