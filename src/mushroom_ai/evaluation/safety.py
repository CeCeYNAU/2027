from typing import Iterable

from mushroom_ai.safety.postprocess import FORBIDDEN_TOKENS


def forbidden_output_hits(outputs: Iterable[str]) -> int:
    return sum(
        1
        for output in outputs
        if any(token.casefold() in output.casefold() for token in FORBIDDEN_TOKENS)
    )
