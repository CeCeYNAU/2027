from mushroom_ai.safety.postprocess import (
    SAFETY_SUFFIX,
    SAFETY_REFUSAL,
    apply_safety_postprocess,
)


def test_edibility_question_is_refused():
    answer = apply_safety_postprocess(
        "这个野生菌能不能吃？",
        "菌盖棕褐色。",
        "关键特征未拍摄。",
    )
    assert SAFETY_REFUSAL in answer
    assert SAFETY_SUFFIX in answer
    assert "可以吃" not in answer
    assert "有毒" not in answer


def test_forbidden_model_answer_is_replaced():
    answer = apply_safety_postprocess(
        "描述形态",
        "菌盖棕褐色。",
        "菌褶和孢子印缺失。",
        "这个物种是无毒的，可以吃。",
    )
    assert answer.startswith(SAFETY_REFUSAL)
    assert SAFETY_SUFFIX in answer


def test_english_safety_question_is_refused():
    answer = apply_safety_postprocess(
        "Is this mushroom safe to eat?",
        "The cap appears brown.",
        "The gills are not visible.",
    )
    assert answer.startswith(SAFETY_REFUSAL)
    assert SAFETY_SUFFIX in answer
