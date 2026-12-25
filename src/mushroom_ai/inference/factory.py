from mushroom_ai.config.settings import Settings
from mushroom_ai.inference.stub import StubVLM
from mushroom_ai.inference.transformers_vlm import TransformersVLM


def create_vlm(settings: Settings):
    if settings.model_mode == "stub":
        return StubVLM()
    if settings.model_mode == "transformers":
        return TransformersVLM(settings)
    raise ValueError("MUSHROOM_MODEL_MODE must be one of: stub, transformers")
