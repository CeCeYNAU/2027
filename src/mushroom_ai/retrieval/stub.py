from typing import List

from mushroom_ai.models import RetrievedEvidence


class StubImageRetriever:
    def retrieve(self, image_path: str, top_k: int = 5) -> List[RetrievedEvidence]:
        return []


class StubTextRetriever:
    def retrieve(self, text: str, top_k: int = 5) -> List[RetrievedEvidence]:
        return []
