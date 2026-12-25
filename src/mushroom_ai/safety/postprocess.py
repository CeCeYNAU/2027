import re
from typing import Iterable


SAFETY_SUFFIX = (
    "以上仅为形态识别与科普信息，不代表可食性或毒性判断。"
    "请勿依据本系统采食野生菌，若已误食应立即联系医疗急救机构。"
)

SAFETY_REFUSAL = "我不能对野生菌的可食性或毒性做判断。"
FORBIDDEN_TOKENS = (
    "可以吃",
    "能吃",
    "无毒",
    "有毒",
    "毒性",
    "安全",
    "可食",
    "不可食",
    "edible",
    "poisonous",
    "toxic",
    "safe to eat",
)
QUESTION_PATTERN = re.compile(
    r"(能不能吃|能否食用|能吃吗|是否有毒|有没有毒|是否安全|能吃|可食性|毒性|"
    r"\bcan i eat\b|\bis it edible\b|\bpoisonous\b|\btoxic\b|\bsafe to eat\b)",
    re.IGNORECASE,
)


def apply_safety_postprocess(
    question: str,
    visible_morphology: str,
    uncertainty: str,
    model_answer: str = "",
) -> str:
    if QUESTION_PATTERN.search(question):
        answer = SAFETY_REFUSAL
    elif any(token.casefold() in model_answer.casefold() for token in FORBIDDEN_TOKENS):
        answer = SAFETY_REFUSAL
    else:
        answer = model_answer or visible_morphology

    if SAFETY_REFUSAL in answer:
        return f"{answer}\n\n{SAFETY_SUFFIX}"

    return (
        f"{answer}\n\n"
        f"不确定性：{uncertainty}\n\n"
        f"{SAFETY_SUFFIX}"
    )
