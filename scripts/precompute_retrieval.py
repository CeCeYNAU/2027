import argparse
import json
from pathlib import Path

from mushroom_ai.retrieval.offline import precompute_retrieval


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="data/retrieval/precomputed.jsonl")
    args = parser.parse_args()

    records = []
    with Path(args.input).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    path = precompute_retrieval(records, args.output)
    print(f"Wrote precomputed retrieval records to {path}")


if __name__ == "__main__":
    main()
