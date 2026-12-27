"""Record reproducibility across two independent laptop verification runs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fungi.io import ROOT, check, lines, read, save, sha256
from fungi.ops.package import checked_run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "artifacts/verification/repeat.json")
    a = p.parse_args()
    check(a.first.resolve() != a.second.resolve(), "需要两次不同的运行")
    runs = [checked_run(p) for p in (a.first, a.second)]
    logs = [lines(folder / "train.jsonl") for folder, _ in runs]
    max_steps = runs[0][1]["optimizer_steps"]
    check(len(logs[0]) == len(logs[1]) == max_steps, "两次训练更新次数不同")
    check(
        all(
            all(left[k] == right[k] for k in ("step", "lr", "loss", "grad_norm"))
            for left, right in zip(*logs)
        ),
        "学习率、梯度范数或损失不同",
    )
    hashes = []
    for folder, _ in runs:
        hashes.append(
            {
                name: sha256(folder / "checkpoints" / f"step_{max_steps:06d}" / name)
                for name in ("adapter_model.safetensors", "classifier.safetensors")
            }
        )
    check(hashes[0] == hashes[1], "最终权重不同")
    path = runs[1][0]
    model = read(path / "experiment.json")
    extra = read(path / "continue.json")
    details = dict(
        passed=True,
        per_step_equal=True,
        final_weights_equal=True,
        steps=max_steps,
        weights=hashes[0],
        runs=[res for _, res in runs],
        protocol=model["protocol"],
        revision=model["revision"],
        software=read(path / "environment.json"),
        labels=model["labels"],
        manifest_id=model["manifest_id"],
        max_image_tokens=extra["max_image_tokens"],
        max_sequence=extra["max_sequence"],
        delta=extra["delta"],
        leakage_warning="Only fitting four debugging specimens. Not a measure of generalization.",
    )
    save(a.out, details)
    print("Replayed", max_steps, "identical updates", hashes[0], flush=True)


if __name__ == "__main__":
    main()
