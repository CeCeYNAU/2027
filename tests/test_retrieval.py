from mushroom_ai.retrieval.offline import precompute_retrieval
from mushroom_ai.retrieval.fusion import reciprocal_rank_fusion
from mushroom_ai.models import RetrievedEvidence


def test_reciprocal_rank_fusion_deduplicates_species():
    evidence = RetrievedEvidence(
        species_id="sp1",
        name="A",
        morphology="形态",
        score=0.8,
    )
    result = reciprocal_rank_fusion([[evidence], [evidence]], top_k=5)
    assert len(result) == 1
    assert result[0].species_id == "sp1"


def test_precomputed_retrieval_is_jsonl(tmp_path):
    output = tmp_path / "retrieval.jsonl"
    precompute_retrieval(
        [{"sample_id": "s1", "retrieved": [{"species_id": "sp1"}]}],
        output,
    )
    text = output.read_text(encoding="utf-8")
    assert '"sample_id": "s1"' in text
