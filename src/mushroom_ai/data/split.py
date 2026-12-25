import hashlib
import random
from collections import defaultdict
from typing import Dict, Iterable, List, Literal, Sequence, Tuple

from mushroom_ai.models import Specimen


SplitName = Literal["train", "validation", "test"]


def _stable_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def group_split(
    specimens: Sequence[Specimen],
    seed: int = 42,
    test_ratio: float = 0.15,
    validation_ratio: float = 0.15,
) -> Dict[SplitName, List[Specimen]]:
    if test_ratio < 0 or validation_ratio < 0 or test_ratio + validation_ratio >= 1:
        raise ValueError("test_ratio and validation_ratio must be non-negative and sum below 1")

    by_species: Dict[str, List[Specimen]] = defaultdict(list)
    for specimen in specimens:
        by_species[specimen.species_id].append(specimen)

    species_ids = sorted(by_species, key=lambda value: _stable_key(f"{seed}:{value}"))
    rng = random.Random(seed)
    rng.shuffle(species_ids)

    test_count = max(1, round(len(species_ids) * test_ratio)) if species_ids else 0
    validation_count = max(1, round(len(species_ids) * validation_ratio)) if species_ids else 0
    test_ids = set(species_ids[:test_count])
    validation_ids = set(species_ids[test_count:test_count + validation_count])

    result: Dict[SplitName, List[Specimen]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    for species_id, rows in by_species.items():
        if species_id in test_ids:
            split_name: SplitName = "test"
        elif species_id in validation_ids:
            split_name = "validation"
        else:
            split_name = "train"
        for row in rows:
            copied = row.model_copy(update={"split": split_name})
            result[split_name].append(copied)
    return result


def validate_no_leakage(splits: Dict[SplitName, List[Specimen]]) -> Tuple[bool, str]:
    groups = {
        split_name: {
            ("species", row.species_id)
            for row in rows
        } | {
            ("specimen", row.specimen_id)
            for row in rows
        }
        for split_name, rows in splits.items()
    }
    for left_name, left in groups.items():
        for right_name, right in groups.items():
            if left_name >= right_name:
                continue
            overlap = left & right
            if overlap:
                return False, f"Leakage between {left_name} and {right_name}: {sorted(overlap)}"
    return True, "No species/specimen leakage detected"
