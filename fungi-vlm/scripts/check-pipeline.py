"""Integration test of formal code paths on disposable colored tensors, never the research cohorts."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fungi.io import ROOT, check, digest, file_index, lines, read, save, sha256


def fixture(folder):
    folder.mkdir(parents=True)
    rng = np.random.default_rng(20261227)
    rows = []
    pilot = []
    labels = ["pattern-A", "pattern-B", "pattern-C"]

    def row(label, group, side, channel, kind="photo"):
        uid = f"fixture_{len(rows) + len(pilot):03}"
        p = folder / (uid + ".png")
        a = rng.integers(5, 95, (160, 160, 3), dtype=np.uint8)
        a[:, :, channel % 3] += 120
        Image.fromarray(a).save(p)
        return dict(
            id=uid,
            label=label,
            path=p.name,
            side=side,
            kind=kind,
            group=group,
            specimen=group,
            sha256=sha256(p),
            pixels=digest(a[0].tolist()),
        )

    for i, name in enumerate(labels):
        for g, side in enumerate(("A", "B")):
            group = i + 10 * g
            rows.append(row(name, group, side, i))
            rows.append(row(name, group, side, i, "render"))
    for i, side in enumerate(("unknown_val", "unknown_test")):
        for c in range(2):
            rows.append(row("unknown" + str(i), 20 + i, side, c))
    for i in range(4):
        for j in range(6):
            pilot.append(
                dict(row("pilot" + str(i), 30 + i, "smoke", i), use="fit" if j < 4 else "check")
            )
    save(
        folder / "strict.json",
        dict(profile="strict", labels=labels, rows=rows, manifest_id=digest(rows), chinese={}),
    )
    save(folder / "smoke.json", dict(rows=pilot, labels=sorted({r["label"] for r in pilot}), chinese={}))
    save(folder / "SHA256SUMS.json", file_index(folder))


def main():
    stage = ROOT / ".local" / datetime.now().strftime("fixture-%Y%m%d-%H%M%S")
    data = stage / "synthetic"
    fixture(data)
    cfg = yaml.safe_load((ROOT / "configs/laptop_2b.yaml").read_text(encoding="utf-8"))
    cfg.update(
        data_dir=str(data), output_dir=str(stage), epochs=1, checkpoint_every=1, pixels=256, dropout=0.05
    )
    config = stage / "test.yaml"
    config.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf8")
    env = {
        **os.environ,
        "FUNGI_DATA": str(data),
        "FUNGI_RUNS": str(stage),
        "PYTHONUTF8": "1",
        "HF_HUB_OFFLINE": "1",
    }

    def cli(*args):
        print("Synthetic fixture", *args, flush=True)
        subprocess.run(
            [sys.executable, "-u", "-m", "fungi", *map(str, args)], check=True, cwd=ROOT, env=env
        )

    def trial(name, variant, mode, *argv):
        cli(
            "train",
            "--config",
            config,
            "--variant",
            variant,
            "--mode",
            mode,
            "--run",
            stage / name,
            *argv,
        )

    trial("m2", "M2", "serial-folds")
    m2 = stage / "m2"
    check(read(m2 / "results.json")["group"]["n"] == 6, "合并折数错误")
    for d in (m2 / "fold_a", m2 / "fold_b"):
        log = read(d / "train.json")
        check(
            log["updates"] == 2 and log["delta"]["lora"] > 0 and log["delta"]["head"] > 0,
            "双折优化器错误",
        )
        check(sum(r["kind"] == "render" for r in lines(d / "schedule.jsonl")) == 1, "渲染配额错误")
    original = m2 / "fold_a"
    replay = stage / "resume/fold_a"
    replay.mkdir(parents=True)
    shutil.copyfile(original / "experiment.json", replay / "experiment.json")
    old = "checkpoints/step_000001"
    shutil.copytree(original / old, replay / old)
    save(replay / "latest.json", dict(checkpoint="step_000001", step=1))
    trial("resume", "M2", "one-fold", "--resume")
    for key in ("adapter_model.safetensors", "classifier.safetensors"):
        suffix = Path("checkpoints/step_000002") / key
        check(sha256(original / suffix) == sha256(replay / suffix), "中断后权重与连续运行不同 " + key)
    trial("b1", "B1", "one-fold")
    freeze = read(stage / "b1/fold_a/train.json")
    check(
        freeze["delta"]["head"] > 0
        and freeze["delta"]["lora"] == 0
        and read(stage / "b1/fold_a/layers.json")["lora_layers"] == 0,
        "冻结实验错误",
    )
    trial("full", "M1", "full")
    full = stage / "full/fold_all"
    check(
        not (full / "known.jsonl").exists() and not (full / "unknown_test.jsonl").exists(),
        "全量拟合不应访问留出评测图",
    )
    cli("export", "--model", full, "--out", stage / "bundle")
    cli(
        "predict",
        "--model",
        stage / "bundle",
        "--config",
        config,
        "--image",
        data / "fixture_000.png",
        "--out",
        stage / "predict.json",
    )
    result = read(stage / "predict.json")
    check(
        result["status"] in {"候选", "无法确认"}
        and (len(result["top3"]) == 3) == (result["status"] == "候选"),
        "拒识输出错误",
    )
    record = dict(
        passed=True,
        input="synthetic_only",
        size=2,
        steps_per_fold=2,
        serial_folds=True,
        head_only=True,
        adapter=True,
        render_quota=True,
        holdout_predictions=6,
        dropout=0.05,
        interrupted_replay_identical=True,
        full_export=True,
        prediction=True,
    )
    save(ROOT / "artifacts/verification/synthetic.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    main()
