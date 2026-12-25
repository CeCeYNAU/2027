from typing import List

from mushroom_ai.models import RetrievedEvidence


class StubVLM:
    def analyze(
        self,
        image_path: str,
        instruction: str,
        evidence: List[RetrievedEvidence],
    ) -> dict:
        if not evidence or max((item.score for item in evidence), default=0.0) < 0.1:
            return {
                "visible_morphology": "当前未加载真实形态库，无法可靠描述目标。",
                "uncertainty": "未获得有效检索证据，关键形态特征可能缺失。",
                "model_answer": "证据不足，拒绝下结论。",
            }
        names = "、".join(item.name for item in evidence)
        return {
            "visible_morphology": "当前为 Stub 输出，未对目标图像进行真实视觉分析。",
            "uncertainty": "未加载真实视觉和形态模型；相似种只能作为待核验线索。",
            "model_answer": f"可见特征待视觉模型核验；检索候选包括：{names}。",
        }
