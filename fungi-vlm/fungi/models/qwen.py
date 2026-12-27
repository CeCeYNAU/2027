"""Qwen3-VL feature extraction and PEFT layers, without the language-model logits."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file, save_file
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

from fungi.data.dataset import open_image
from fungi.io import check, read, save
from fungi.models.download import manifest

TARGETS = r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"


def choose_gpu(i):
    check(torch.cuda.is_available(), "需要 NVIDIA CUDA 版 PyTorch，禁止静默切换 CPU")
    check(0 <= i < torch.cuda.device_count(), f"找不到 GPU {i}")
    torch.cuda.set_device(i)
    check(torch.cuda.is_bf16_supported(), "该配置需要 BF16，请检查显卡和 CUDA 环境")
    return torch.device("cuda", i)


def last_valid(hidden, mask):
    pos = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    last = pos.masked_fill(~mask.bool(), -1).amax(1)
    return hidden[torch.arange(mask.shape[0], device=mask.device), last]


def trainable(module):
    return {n: p for n, p in module.named_parameters() if p.requires_grad}


class Classifier(nn.Module):
    def __init__(self, cfg, nclass, gpu, variant):
        super().__init__()
        self.cfg = cfg
        self.device0 = choose_gpu(gpu)
        self.use_lora = variant != "B1"
        self.variant = variant
        self.revision = manifest(cfg["size"])["sha"]
        self.processor = AutoProcessor.from_pretrained(
            cfg["model_path"], local_files_only=True, trust_remote_code=False, use_fast=True
        )
        self.budget = cfg["pixels"] ** 2
        ip = self.processor.image_processor
        ip.size = {"shortest_edge": min(128**2, self.budget), "longest_edge": self.budget}
        ip.min_pixels, ip.max_pixels = ip.size["shortest_edge"], self.budget
        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": cfg["prompt"]}]}
        ]
        self.text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        opts = {}
        check(cfg["precision"] in {"nf4", "bf16"}, "未知精度选项")
        if cfg["precision"] == "nf4":
            opts["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=["visual", "lm_head"],
            )
        raw, info = Qwen3VLForConditionalGeneration.from_pretrained(
            cfg["model_path"],
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.bfloat16,
            device_map={"": gpu},
            attn_implementation="sdpa",
            output_loading_info=True,
            **opts,
        )
        missing = [k for k in info["missing_keys"] if k != "lm_head.weight"]
        check(
            not missing and not info["mismatched_keys"] and not info["unexpected_keys"],
            f"基座权重结构与运行时不匹配 {missing[:3]} {info['unexpected_keys'][:3]}",
        )
        raw.requires_grad_(False)
        self.projection = cfg.get("patch_projection", "conv3d")
        check(self.projection in ("linear", "conv3d"), "无法识别的图像块投影")
        if self.projection == "linear":
            from fungi.models.patches import SinglePatchLinear

            patch_embed = raw.model.visual.patch_embed
            patch_embed.proj = SinglePatchLinear(patch_embed.proj)
        raw.config.use_cache = False
        raw.config.text_config.use_cache = False
        self.width = raw.config.text_config.hidden_size
        self.image_id = raw.config.image_token_id
        self.merge = raw.config.vision_config.spatial_merge_size
        self.patch = raw.config.vision_config.patch_size
        self.layers = raw.config.text_config.num_hidden_layers
        if self.use_lora:
            # Non-reentrant checkpointing permits fully frozen input embeddings. Keep the
            # frozen vision tower and embeddings in BF16 instead of globally upcasting them.
            raw.model.language_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            layer_cfg = LoraConfig(
                r=cfg["rank"],
                lora_alpha=cfg["alpha"],
                lora_dropout=cfg["dropout"],
                target_modules=TARGETS,
                bias="none",
                inference_mode=False,
            )
            self.net = get_peft_model(raw, layer_cfg)
        else:
            self.net = raw
        self.head = nn.Sequential(
            nn.LayerNorm(self.width, elementwise_affine=False), nn.Linear(self.width, nclass)
        ).to(device=self.device0, dtype=torch.float32)
        self.layout = self.audit_layers()
        self.train()

    @property
    def core(self):
        return (self.net.get_base_model() if self.use_lora else self.net).model

    def audit_layers(self):
        import bitsandbytes as bnb

        quantized = [(n, m) for n, m in self.core.named_modules() if isinstance(m, bnb.nn.Linear4bit)]
        check(not any(n.startswith("visual.") for n, _ in quantized), "视觉编码器不应量化")
        if self.cfg["precision"] == "nf4":
            check(len(quantized) == 7 * self.layers, f"4-bit 层数量错误 {len(quantized)}")
            check(
                all(
                    m.weight.quant_type == "nf4"
                    and m.weight.compress_statistics
                    and m.compute_dtype == torch.bfloat16
                    for _, m in quantized
                ),
                "NF4 配置不一致",
            )
        else:
            check(not quantized, "BF16 配置混入量化层")
        params = trainable(self.net)
        check(
            all(".language_model.layers." in k and ".lora_" in k for k in params),
            "有非语言层适配器进入优化器",
        )
        count = sum(".lora_A." in k for k in params)
        check(count == (self.layers * 4 if self.use_lora else 0), f"LoRA 注入数量异常 {count}")
        check(all(p.device == self.device0 for p in self.parameters()), "模型未完整绑定当前 GPU")
        check(all(not p.requires_grad for p in self.core.visual.parameters()), "视觉编码器意外解冻")
        return dict(
            nf4_layers=len(quantized),
            lora_layers=count,
            hidden=self.width,
            lora_params=sum(x.numel() for x in params.values()),
            head_params=sum(x.numel() for x in self.head.parameters()),
            trainable=sum(x.numel() for x in trainable(self).values()),
            vision_dtype=str(self.core.visual.dtype),
            attention="sdpa",
            patch_projection=self.projection,
            dtype=sorted(set(str(x.dtype) for x in trainable(self).values())),
            target_names=sorted(params),
        )

    def train(self, mode=True):
        super().train(mode)
        self.core.visual.eval()
        if not self.use_lora:
            self.net.eval()
        return self

    def encode(self, file):
        return self.encode_pixels(open_image(file))

    def encode_pixels(self, im):
        inputs = self.processor(
            text=[self.text], images=[im], padding=False, truncation=False, return_tensors="pt"
        )
        data = {k: inputs[k] for k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")}
        nvisual = int(data["image_grid_thw"].prod(dim=-1).sum().item()) // self.merge**2
        ntext = data["input_ids"].shape[1]
        check(
            nvisual > 0 and nvisual == int((data["input_ids"] == self.image_id).sum()),
            "图像 token 与处理器输出不一致",
        )
        check(nvisual * (self.merge * self.patch) ** 2 <= self.budget, "图像超出预算")
        check(ntext <= self.cfg["max_tokens"], f"序列 {ntext} 超出预算，禁止截断图像占位符")
        check(bool(data["attention_mask"].any()), "提示为空")
        return data

    def features(self, batch):
        feed = {k: v.to(self.device0, non_blocking=False) for k, v in batch.items()}
        result = self.core(**feed, use_cache=False, return_dict=True, output_hidden_states=False)
        return last_valid(result.last_hidden_state, feed["attention_mask"]).float()

    def forward(self, batch):
        return self.head(self.features(batch))

    def save_weights(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        if self.use_lora:
            state = get_peft_model_state_dict(self.net, save_embedding_layers=False)
            check(state and all("lora_" in key for key in state), "预期仅导出适配器参数")
            save_file(
                {k: v.detach().cpu().contiguous() for k, v in state.items()},
                str(folder / "adapter_model.safetensors"),
            )
            self.net.peft_config["default"].save_pretrained(folder)
            config = read(folder / "adapter_config.json")
            config.update(
                base_model_name_or_path=manifest(self.cfg["size"])["id"],
                revision=self.revision,
                inference_mode=True,
            )
            save(folder / "adapter_config.json", config)
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in self.head.state_dict().items()},
            str(folder / "classifier.safetensors"),
        )

    def load_weights(self, folder):
        folder = Path(folder)
        if self.use_lora:
            weights = load_file(str(folder / "adapter_model.safetensors"))
            expected = get_peft_model_state_dict(self.net, save_embedding_layers=False)
            check(set(expected) == set(weights), "适配器层名不匹配")
            res = set_peft_model_state_dict(self.net, weights)
            check(
                not res.unexpected_keys and not any("lora_" in k for k in res.missing_keys),
                "LoRA 适配器加载不完整",
            )
        self.head.load_state_dict(load_file(str(folder / "classifier.safetensors")), strict=True)
