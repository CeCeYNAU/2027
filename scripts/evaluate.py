import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--references", required=True)
    parser.add_argument("--track", choices=["quantitative", "generation", "safety"], default="safety")
    args = parser.parse_args()
    print(
        f"Evaluation scaffold ready: track={args.track}, "
        f"predictions={args.predictions}, references={args.references}"
    )


if __name__ == "__main__":
    main()
