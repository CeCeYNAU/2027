from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class Specimen(BaseModel):
    specimen_id: str
    species_id: str
    species_name: str
    image_path: str
    split: Optional[Literal["train", "validation", "test"]] = None


class MorphologyEntry(BaseModel):
    species_id: str
    name: str
    morphology: str
    source: str = ""


class RetrievedEvidence(BaseModel):
    species_id: str
    name: str
    morphology: str
    score: float = Field(ge=0.0, le=1.0)
    image_score: Optional[float] = None
    text_score: Optional[float] = None


class SFTSample(BaseModel):
    sample_id: str
    class_type: Literal["A", "B", "C"]
    images: List[str]
    retrieved: List[RetrievedEvidence] = Field(default_factory=list)
    instruction: str
    output: str


class RecognitionRequest(BaseModel):
    image_path: str
    instruction: str = "描述该真菌的可见形态特征，并与检索结果中的相似种对比差异。"


class RecognitionResponse(BaseModel):
    visible_morphology: str
    similar_species: List[RetrievedEvidence] = Field(default_factory=list)
    uncertainty: str
    answer: str
