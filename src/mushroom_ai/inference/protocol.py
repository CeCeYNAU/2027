from typing import List, Protocol

from mushroom_ai.models import RetrievedEvidence


class VLMInference(Protocol):
    def analyze(
        self,
        image_path: str,
        instruction: str,
        evidence: List[RetrievedEvidence],
    ) -> dict:
        ...
