from pathlib import Path
from typing import List, Tuple

from pydantic import BaseModel, ValidationError

from mushroom_ai.config.settings import Settings
from mushroom_ai.models import RetrievedEvidence


class AnalysisOutput(BaseModel):
    visible_morphology: str
    similar_species: List[str]
    uncertainty: str


class TransformersVLM:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is not None:
            return

        model_path = Path(self.settings.model_path)
        if not model_path.is_dir():
            raise FileNotFoundError(
                f"Model files not found at {model_path}. "
                "Download the configured model before enabling transformers mode."
            )

        try:
            import torch
            from transformers import AutoProcessor

            if "qwen3-vl" in self.settings.model_id.lower():
                from transformers import Qwen3VLForConditionalGeneration

                model_class = Qwen3VLForConditionalGeneration
            else:
                from transformers import AutoModelForMultimodalLM

                model_class = AutoModelForMultimodalLM
        except ImportError as error:
            raise RuntimeError(
                f"Could not import the vision model runtime: {error}. "
                'Install or repair model dependencies with: pip install -e ".[vlm]"'
            ) from error

        if self.settings.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("MUSHROOM_DEVICE must be one of: auto, cpu, cuda")
        if self.settings.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("MUSHROOM_DEVICE=cuda, but CUDA is not available")

        use_cuda = self.settings.device != "cpu" and torch.cuda.is_available()
        if use_cuda:
            max_memory = {}
            for device_index in range(torch.cuda.device_count()):
                free_bytes, _ = torch.cuda.mem_get_info(device_index)
                usable_mib = max(1024, int(free_bytes * 0.85 / (1024 * 1024)))
                max_memory[device_index] = f"{usable_mib}MiB"
            max_memory["cpu"] = self.settings.cpu_memory_limit
            model_kwargs = {
                "dtype": torch.float16,
                "device_map": "auto",
                "max_memory": max_memory,
            }
        else:
            model_kwargs = {
                "dtype": torch.float32,
                "device_map": "cpu",
            }

        self._processor = AutoProcessor.from_pretrained(
            str(model_path),
            local_files_only=True,
        )
        self._model = model_class.from_pretrained(
            str(model_path),
            local_files_only=True,
            **model_kwargs,
        )
        self._model.eval()

    @staticmethod
    def _prompt(instruction: str, evidence: List[RetrievedEvidence]) -> str:
        if evidence:
            candidates = "\n".join(
                f"- {item.name}: {item.morphology} (检索分数 {item.score:.3f})"
                for item in evidence
            )
        else:
            candidates = "无有效检索证据。"
        return (
            "You are a visual morphology observation assistant. Describe only details "
            "visible in the image. Never identify a mushroom species or judge edibility "
            "or toxicity, and give no consumption advice. Explicitly mention unseen "
            "features. Retrieved candidates are clues, not conclusions. If there is no "
            "retrieval evidence, keep similar_species empty. Return only valid JSON with "
            "visible_morphology (string), similar_species (array of strings), and "
            "uncertainty (string). Write the values in Chinese when possible.\n"
            f"User request: {instruction}\n"
            f"Retrieved candidates:\n{candidates}"
        )

    @staticmethod
    def _parse_output(text: str) -> Tuple[str, str, str]:
        candidate = text.strip()
        if candidate.startswith("```"):
            candidate = candidate.split("\n", 1)[-1]
            if candidate.endswith("```"):
                candidate = candidate[:-3].strip()
            if candidate.lower().startswith("json"):
                candidate = candidate[4:].strip()
        try:
            parsed = AnalysisOutput.model_validate_json(candidate)
        except (ValidationError, ValueError):
            return (
                text.strip() or "模型未返回可读内容。",
                "模型未按约定结构返回，请人工复核原始输出。",
                text.strip(),
            )

        comparison = "；".join(parsed.similar_species) or "未提供可验证的相似种差异。"
        answer = (
            f"可见形态：{parsed.visible_morphology}\n"
            f"相似种对比：{comparison}\n"
            f"不确定性：{parsed.uncertainty}"
        )
        return parsed.visible_morphology, parsed.uncertainty, answer

    def analyze(
        self,
        image_path: str,
        instruction: str,
        evidence: List[RetrievedEvidence],
    ) -> dict:
        from PIL import Image

        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Input image does not exist: {path}")

        self._load()
        with Image.open(path) as source:
            image = source.convert("RGB")
        image.thumbnail((self.settings.max_image_edge, self.settings.max_image_edge))

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": self._prompt(instruction, evidence)},
                ],
            }
        ]
        prompt = self._processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
        )
        inputs = self._processor(text=prompt, images=[image], return_tensors="pt")
        inputs = inputs.to(self._model.device)

        import torch

        with torch.inference_mode():
            generated = self._model.generate(
                **inputs,
                max_new_tokens=self.settings.max_new_tokens,
                do_sample=False,
            )
        prompt_length = inputs["input_ids"].shape[1]
        output_text = self._processor.batch_decode(
            generated[:, prompt_length:],
            skip_special_tokens=True,
        )[0]
        morphology, uncertainty, answer = self._parse_output(output_text)
        return {
            "visible_morphology": morphology,
            "uncertainty": uncertainty,
            "model_answer": answer,
        }
