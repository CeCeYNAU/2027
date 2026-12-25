from typing import List, Optional

from mushroom_ai.models import RetrievedEvidence, SFTSample


def build_sft_sample(
    sample_id: str,
    class_type: str,
    images: List[str],
    instruction: str,
    output: str,
    retrieved: Optional[List[RetrievedEvidence]] = None,
) -> SFTSample:
    if class_type not in {"A", "B", "C"}:
        raise ValueError("class_type must be A, B, or C")
    if class_type in {"A", "B"} and not retrieved:
        raise ValueError(f"Class {class_type} requires offline retrieved evidence")
    return SFTSample(
        sample_id=sample_id,
        class_type=class_type,
        images=images,
        retrieved=retrieved or [],
        instruction=instruction,
        output=output,
    )
