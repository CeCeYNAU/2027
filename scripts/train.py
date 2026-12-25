import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--sft", required=True)
    parser.add_argument("--retrieval-jsonl", required=True)
    parser.add_argument("--backend", choices=["ms-swift", "llama-factory"], default="ms-swift")
    parser.add_argument("--smoke-steps", type=int, default=100)
    args = parser.parse_args()
    print(
        "Training adapter scaffold; "
        f"model={args.model}, backend={args.backend}, "
        f"sft={args.sft}, precomputed_retrieval={args.retrieval_jsonl}, "
        f"smoke_steps={args.smoke_steps}"
    )


if __name__ == "__main__":
    main()
