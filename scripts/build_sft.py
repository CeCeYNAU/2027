import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="data/sft/train.jsonl")
    parser.add_argument("--a-ratio", type=float, default=0.5)
    parser.add_argument("--b-ratio", type=float, default=0.2)
    parser.add_argument("--c-ratio", type=float, default=0.3)
    args = parser.parse_args()
    total = args.a_ratio + args.b_ratio + args.c_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError("A/B/C ratios must sum to 1")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    print(f"SFT builder scaffold ready: input={args.input}, output={args.output}")


if __name__ == "__main__":
    main()
