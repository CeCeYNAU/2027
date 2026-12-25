import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


MODEL_FILES = [
    "added_tokens.json",
    "chat_template.json",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]


def main():
    parser = argparse.ArgumentParser(description="Download a local vision-language model snapshot")
    parser.add_argument("--repo-id", default="HuggingFaceTB/SmolVLM-256M-Instruct")
    parser.add_argument("--local-dir", default="models/SmolVLM-256M-Instruct")
    args = parser.parse_args()

    destination = Path(args.local_dir)
    destination.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=args.repo_id,
        local_dir=str(destination),
        allow_patterns=MODEL_FILES,
    )
    print(f"Model snapshot downloaded to {destination.resolve()}")


if __name__ == "__main__":
    main()
