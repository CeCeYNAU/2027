"""Compare the local Qwen architecture and weight index on the meta device, without GPU allocation."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

from fungi.io import ROOT, check, load_config, read, save
from fungi.models.download import files, manifest, matches


def inspect(cfg, require_all):
    import torch
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import AutoConfig, Qwen3VLForConditionalGeneration

    from fungi.models.patches import SinglePatchLinear
    from fungi.models.qwen import TARGETS

    path = Path(cfg["model_path"])
    size = cfg["size"]
    spec = manifest(size)
    for f in files(spec):
        if "lfs" not in f or require_all:
            check(matches(path / f["rfilename"], f), f"未通过模型文件校验 {f['rfilename']}")
    base = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    with init_empty_weights(include_buffers=True):
        model = Qwen3VLForConditionalGeneration(base)
    check(all(x.is_meta for x in model.parameters()), "空权重验证时意外分配了模型参数")
    block = model.model.visual.patch_embed
    linear = SinglePatchLinear(block.proj)
    check(linear.weight is block.proj.weight, "视觉投影未共享权重")
    shapes = {name: list(p.shape) for name, p in model.state_dict().items()}
    if size == 8:
        mapping = read(path / "model.safetensors.index.json")["weight_map"]
        check(
            set(mapping) == set(shapes), f"权重索引和模型不匹配 {list(set(mapping) ^ set(shapes))[:5]}"
        )
    else:
        if base.tie_word_embeddings:
            shapes.pop("lm_head.weight", None)
        mapping = {k: "model.safetensors" for k in shapes}
    verified = []
    dtypes = Counter()
    for file in sorted(set(mapping.values())):
        shard = path / file
        if not shard.is_file() and not require_all:
            continue
        with safe_open(shard, framework="pt", device="cpu") as z:
            check(set(z.keys()) == {k for k, v in mapping.items() if v == file}, "分片键名异常 " + file)
            for name in z.keys():
                view = z.get_slice(name)
                check(view.get_shape() == shapes[name], f"张量尺寸不符 {name}")
                dtypes[view.get_dtype()] += 1
        verified.append(file)
    layers = base.text_config.num_hidden_layers
    targets = [m for k, m in model.named_modules() if re.fullmatch(TARGETS, k)]
    matrices = [
        m
        for k, m in model.named_modules()
        if k.startswith("model.language_model.layers.") and isinstance(m, torch.nn.Linear)
    ]
    check(len(targets) == 4 * layers and len(matrices) == 7 * layers, "微调层筛选不符")
    check(not torch.cuda.is_initialized(), "结构静态检查不应使用 GPU")
    result = dict(
        size=size,
        revision=spec["sha"],
        using_meta=True,
        weights_complete=len(verified) == len(set(mapping.values())),
        tensors=len(shapes),
        verified_shards=verified,
        verified_tensor_types=dict(dtypes),
        patch_kernel=list(linear.weight.shape),
        layers=layers,
        hidden_size=base.text_config.hidden_size,
        expected_nf4=len(matrices),
        expected_lora=len(targets),
        expected_lora_params=sum((m.in_features + m.out_features) * cfg["rank"] for m in targets),
        quantizable_weights=sum(m.weight.numel() for m in matrices),
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/workstation_8b.yaml")
    p.add_argument("--require-all", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    record = inspect(cfg, args.require_all)
    save(ROOT / "artifacts/verification" / f"architecture-{cfg['size']}b.json", record)
    print(record, flush=True)
