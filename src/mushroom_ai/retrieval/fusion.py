from collections import defaultdict
from typing import Iterable, List

from mushroom_ai.models import RetrievedEvidence


def reciprocal_rank_fusion(
    ranked_lists: Iterable[List[RetrievedEvidence]],
    top_k: int = 5,
    k: int = 60,
) -> List[RetrievedEvidence]:
    scores = defaultdict(float)
    evidence_by_id = {}
    for ranked in ranked_lists:
        for rank, evidence in enumerate(ranked, start=1):
            evidence_by_id[evidence.species_id] = evidence
            scores[evidence.species_id] += 1.0 / (k + rank)
    ordered = sorted(scores, key=lambda species_id: (-scores[species_id], species_id))
    return [
        evidence_by_id[species_id].model_copy(update={"score": min(1.0, scores[species_id])})
        for species_id in ordered[:top_k]
    ]


def weighted_fusion(
    image_results: List[RetrievedEvidence],
    text_results: List[RetrievedEvidence],
    image_weight: float = 0.6,
    text_weight: float = 0.4,
    top_k: int = 5,
) -> List[RetrievedEvidence]:
    combined = {}
    for evidence in image_results:
        combined[evidence.species_id] = evidence.model_copy(
            update={"image_score": evidence.score}
        )
    for evidence in text_results:
        existing = combined.get(evidence.species_id)
        if existing:
            score = min(
                1.0,
                image_weight * (existing.image_score or 0.0)
                + text_weight * evidence.score,
            )
            combined[evidence.species_id] = existing.model_copy(
                update={
                    "text_score": evidence.score,
                    "morphology": existing.morphology or evidence.morphology,
                    "score": score,
                }
            )
        else:
            combined[evidence.species_id] = evidence.model_copy(
                update={"text_score": evidence.score, "score": text_weight * evidence.score}
            )
    return sorted(combined.values(), key=lambda item: (-item.score, item.species_id))[:top_k]
