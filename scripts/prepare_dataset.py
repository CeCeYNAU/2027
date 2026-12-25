"""Prepare and validate the specimen-level dataset."""
import argparse
import json
from pathlib import Path

from mushroom_ai.data.split import group_split, validate_no_leakage
from mushroom_ai.models import Specimen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="JSONL of specimen records")
    parser.add_argument("--output", default="data/splits")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    args = parser.parse_args()

    specimens = []
    with Path(args.input).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                specimens.append(Specimen.model_validate(json.loads(line)))

    splits = group_split(
        specimens,
        seed=args.seed,
        test_ratio=args.test_ratio,
        validation_ratio=args.validation_ratio,
    )
    valid, message = validate_no_leakage(splits)
    if not valid:
        raise RuntimeError(message)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for split_name, rows in splits.items():
        path = output / f"{split_name}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(row.model_dump_json() + "\n")
    print(message)


if __name__ == "__main__":
    main()
