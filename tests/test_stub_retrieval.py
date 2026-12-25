from mushroom_ai.retrieval.stub import StubImageRetriever, StubTextRetriever


def test_stub_retrievers_do_not_invent_species_candidates():
    assert StubImageRetriever().retrieve("image.jpg") == []
    assert StubTextRetriever().retrieve("morphology") == []
