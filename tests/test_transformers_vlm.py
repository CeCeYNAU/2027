import pytest

from mushroom_ai.config.settings import Settings
from mushroom_ai.inference.factory import create_vlm
from mushroom_ai.inference.transformers_vlm import TransformersVLM


def test_factory_keeps_stub_as_default():
    assert create_vlm(Settings()).__class__.__name__ == "StubVLM"


def test_factory_can_select_transformers_without_loading_weights(tmp_path):
    model = create_vlm(
        Settings(model_mode="transformers", model_path=str(tmp_path / "weights"))
    )
    assert isinstance(model, TransformersVLM)
    assert model._model is None


def test_parser_reads_structured_model_output():
    morphology, uncertainty, answer = TransformersVLM._parse_output(
        '{"visible_morphology":"菌盖呈褐色","similar_species":["候选甲"],'
        '"uncertainty":"菌褶不可见"}'
    )
    assert morphology == "菌盖呈褐色"
    assert uncertainty == "菌褶不可见"
    assert "候选甲" in answer


def test_parser_marks_unstructured_output_for_review():
    morphology, uncertainty, answer = TransformersVLM._parse_output("普通文本回答")
    assert morphology == "普通文本回答"
    assert "人工复核" in uncertainty
    assert answer == "普通文本回答"


def test_missing_local_model_fails_explicitly(tmp_path):
    adapter = TransformersVLM(
        Settings(model_path=str(tmp_path / "missing-model"))
    )
    with pytest.raises(FileNotFoundError, match="Download the configured model"):
        adapter._load()
