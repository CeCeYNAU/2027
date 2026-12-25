from typing import List, Protocol

from mushroom_ai.models import MorphologyEntry, RetrievedEvidence


class ImageRetriever(Protocol):
    def retrieve(self, image_path: str, top_k: int = 5) -> List[RetrievedEvidence]:
        ...


class TextRetriever(Protocol):
    def retrieve(self, text: str, top_k: int = 5) -> List[RetrievedEvidence]:
        ...
