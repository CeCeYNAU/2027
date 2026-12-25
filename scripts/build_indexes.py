import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Framework entry point for BioCLIP/text index builders")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="data/indexes")
    args = parser.parse_args()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    print(f"Index adapter scaffold ready: data={args.data}, output={args.output}")


if __name__ == "__main__":
    main()
