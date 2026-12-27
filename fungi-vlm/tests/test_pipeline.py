"""Checks of the experiment contract, without loading a foundation model."""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from fungi.__main__ import parser
from fungi.evaluation.metrics import aggregate, evaluate_fold, validate_predictions
from fungi.io import ROOT, lines, load_config, read, save, savel
from fungi.models.download import manifest
from fungi.ops.archives import verify_zip, write_zip
from fungi.ops.workstation import command, verified_trials


def example(fold):
    def row(side, ident, group, label, probs):
        return dict(
            split=side, id=ident, group=group, specimen=group, truth=label, fold=fold, probs=probs
        )

    a = fold == "A"
    return dict(
        known=[
            row("known", "x" + fold, 10 if a else 20, "x", [0.9, 0.1]),
            row("known", "y" + fold, 11 if a else 21, "y", [0.2, 0.8]),
        ],
        unknown_val=[row("unknown_val", "v", 30, "v", [0.6, 0.4])],
        unknown_test=[row("unknown_test", "t", 40, "t", [0.51, 0.49])],
    )


def two_folds(root):
    for fold in ("A", "B"):
        scores = example(fold)
        out = root / ("fold_" + fold.lower())
        save(
            out / "experiment.json",
            dict(
                fold=fold,
                labels=["x", "y"],
                variant="M1",
                manifest_id="same",
                model_id="unit",
                profile="strict",
                seed=13,
                protocol={"config": 1},
                training_groups=[20, 21] if fold == "A" else [10, 11],
                heldout_ids=[r["id"] for r in scores["known"]],
            ),
        )
        evaluate_fold(out, fold, ["x", "y"], scores, 0.1)


class TestAggregates(unittest.TestCase):
    def setUp(self):
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        two_folds(self.root)

    def test_fold_completeness(self):
        result = aggregate(self.root)
        self.assertEqual(result["group"]["n"], 4)
        self.assertEqual(result["group"]["macro_f1"], 1)
        self.assertEqual(result["unknown_far_mean"], 0)
        self.assertEqual(result["selective_photo"]["coverage"], 1)

    def test_duplicate_heldout(self):
        f = self.root / "fold_b/known.jsonl"
        savel(f, lines(f) * 2)
        with self.assertRaises(ValueError):
            aggregate(self.root)

    def test_unknown_validation_separate(self):
        scores = example("A")
        scores["unknown_val"][0]["truth"] = "t"
        with self.assertRaises(ValueError):
            validate_predictions(scores, ["x", "y"], "A")

    def test_unknown_invalid_vector(self):
        for v in ([1.5, -0.5], [0.7, 0.6], [0.1, 0.1, 0.8]):
            scores = example("A")
            scores["unknown_test"][0]["probs"] = v
            with self.assertRaises(ValueError):
                validate_predictions(scores, ["x", "y"], "A")

    def test_mismatched_folds(self):
        f = self.root / "fold_a/experiment.json"
        cfg = read(f)
        cfg["model_id"] = "other"
        save(f, cfg)
        with self.assertRaises(ValueError):
            aggregate(self.root)

    def test_test_set_change(self):
        f = self.root / "fold_b/unknown_test.jsonl"
        rows = lines(f)
        rows[0]["id"] = "other"
        savel(f, rows)
        with self.assertRaises(ValueError):
            aggregate(self.root)

    def test_threshold_override(self):
        f = self.root / "fold_a/metrics.json"
        save(f, dict(read(f), threshold=0.3))
        with self.assertRaises(ValueError):
            aggregate(self.root)


class TestDelivery(unittest.TestCase):
    def setUp(self):
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def test_zip_safety(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "配置 示例.txt"
            file.write_text("样例", encoding="utf8")
            path = file.with_suffix(".zip")
            info = write_zip(path, {"config/配置.txt": file})
            verify_zip(path, info, contents=True)
            with zipfile.ZipFile(path) as pack:
                self.assertEqual(pack.read("fungi-vlm/config/配置.txt").decode("utf8"), "样例")
            with self.assertRaises(ValueError):
                write_zip(Path(tmp) / "bad.zip", {"../external": file})
            path.write_bytes(b"broken")
            with self.assertRaises(ValueError):
                verify_zip(path, info)

    def test_vscode_entries(self):
        ws = read(ROOT / "野生菌分类.code-workspace")
        self.assertEqual(ws["folders"][0]["path"], ".")
        for task in read(ROOT / ".vscode/tasks.json")["tasks"]:
            args = task["args"]
            if "-File" in args:
                self.assertTrue((ROOT / args[args.index("-File") + 1]).is_file())
            if "fungi" in args:
                vals = [
                    x.replace("$" + "{input:profile}", "strict").replace("$" + "{input:variant}", "M1")
                    for x in args
                ]
                parser().parse_args(vals[vals.index("fungi") + 1 :])
        for entry in read(ROOT / ".vscode/launch.json")["configurations"]:
            if entry["module"] == "fungi":
                parser().parse_args(entry["args"])

    def test_stage_commands(self):
        for name in ("check", "single", "dual", "baseline", "evaluate", "export"):
            cfg = parser().parse_args(command(name))
            if name in ("single", "dual"):
                self.assertTrue(cfg.quick)
                self.assertEqual(cfg.steps, 10 if name == "single" else 5)
                self.assertEqual(cfg.mode, "single" if name == "single" else "parallel-folds")
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"FUNGI_RUNS": tmp}):
            with self.assertRaises(ValueError):
                command("train")

    def test_dual_guard(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"FUNGI_RUNS": tmp}):
            cfg = load_config("configs/workstation_8b.yaml")
            protocol = {
                k: v for k, v in cfg.items() if k not in ("model_path", "data_dir", "output_dir")
            }
            for tag, ids in (("single", [0]), ("dual", [0, 1])):
                dst = Path(tmp) / tag
                save(dst / "doctor.json", dict(passed=True, revision=manifest(8)["sha"]))
                devices = []
                for gpu in ids:
                    save(dst / f"gpu_{gpu}" / "experiment.json", dict(protocol=protocol))
                    devices.append(
                        dict(
                            gpu=gpu,
                            passed=True,
                            within_target=True,
                            resume={"restored_step": 10, "same_top1": True},
                            budget_probe={"passed": True, "image_tokens": 400, "optimizer_steps": 0},
                            verify={"same_top1": True},
                            optimizer_steps=12,
                        )
                    )
                save(dst / "smoke_report.json", dict(size=8, passed=True, devices=devices))
            self.assertEqual(len(verified_trials(tmp, cfg)), 2)
            self.assertEqual(verified_trials(tmp, dict(cfg, pixels=512)), {})
            for action in ("train", "resume", "final"):
                parsed = parser().parse_args(command(action))
                self.assertEqual(parsed.mode, "full" if action == "final" else "parallel-folds")
                self.assertEqual(parsed.resume, action == "resume")
            bad = Path(tmp) / "dual/smoke_report.json"
            record = read(bad)
            record["devices"][1]["within_target"] = False
            save(bad, record)
            with self.assertRaises(ValueError):
                command("train")


class TestTorch(unittest.TestCase):
    def test_projection(self):
        import torch

        from fungi.models.patches import SinglePatchLinear

        with torch.no_grad():
            m = torch.nn.Conv3d(3, 7, (2, 4, 4), stride=(2, 4, 4))
            f = SinglePatchLinear(m)
            x = torch.randn(8, 3, 2, 4, 4)
            self.assertIs(m.weight, f.weight)
            torch.testing.assert_close(f(x), m(x), atol=1e-5, rtol=1e-5)
            with self.assertRaises(ValueError):
                f(torch.randn(8, 3, 2, 4, 5))

    def test_checkpoint_protocol(self):
        from fungi.training.checkpoints import signature

        cfg = dict(
            model_id="2b",
            revision="rev",
            variant="M1",
            manifest_id="set",
            labels=["b", "a"],
            fold="A",
            protocol=dict(rank=4),
            max_updates=10,
            world=1,
        )
        for key, other in (
            ("labels", ["a", "b"]),
            ("protocol", dict(rank=8)),
            ("world", 2),
            ("revision", "different"),
        ):
            self.assertNotEqual(signature(cfg), signature({**cfg, key: other}))

    def test_last_valid(self):
        import torch

        from fungi.models.qwen import last_valid

        x = torch.arange(24).reshape(2, 4, 3)
        m = torch.tensor([[0, 0, 1, 1], [1, 1, 0, 0]])
        self.assertTrue(torch.equal(last_valid(x, m), torch.stack([x[0, 3], x[1, 1]])))
