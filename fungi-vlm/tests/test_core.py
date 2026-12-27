"""Offline tests that run on any Python 3.11 laptop with numpy, Pillow and PyYAML."""

import copy
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from fungi.data.dataset import load_set, schedule, split_rows
from fungi.data.grouping import binomial, eligible, make_split, sources, validate
from fungi.data.inspect_images import image_record, portable
from fungi.evaluation.metrics import calibrate, classification, decisions, grouping, softmax
from fungi.io import ROOT, digest, file_index, load_config, save, under, verify_index
from fungi.models.download import matches


def toy():
    rows = []
    for label in ("Alpha red", "Beta blue", "Gamma green"):
        for g in ("A", "B"):
            idx = len(rows)
            rows.append(
                dict(
                    id=str(idx),
                    path=str(idx),
                    kind="photo",
                    group=idx,
                    specimen=idx,
                    label=label,
                    side=g,
                    sha256=str(idx),
                    pixels=str(idx),
                )
            )
    for s in ("smoke", "unknown_val", "unknown_test"):
        i = len(rows)
        rows.append(
            dict(
                id=str(i),
                path=str(i),
                kind="photo",
                group=i,
                specimen=i,
                label=s,
                side=s,
                sha256=str(i),
                pixels=str(i),
            )
        )
    return rows, ["Alpha red", "Beta blue", "Gamma green"]


class TestSource(unittest.TestCase):
    def test_blank_values_do_not_group(self):
        g, _ = sources([{"specimen_id": i, "image_folder": ""} for i in range(6)], [], [])
        self.assertEqual(len(set(g.values())), 6)

    def test_transitive_and_fullwidth(self):
        docs = [
            dict(specimen_id=1, image_folder="927-07（1）"),
            dict(specimen_id=2, image_folder="927-07(1)", query_id="L-924-08"),
            dict(specimen_id=3, query_id="l-924-8"),
            dict(specimen_id=4),
            dict(specimen_id=5, exhibit_number="L-924-08"),
        ]
        raw = [dict(specimen_id=i, sha1="a") for i in [3, 4]]
        g, _ = sources(docs, raw, [])
        self.assertEqual(g, {1: 1, 2: 1, 3: 1, 4: 1, 5: 5})

    def test_render_pixel_match(self):
        g, _ = sources(
            [dict(specimen_id=i) for i in [1, 2]],
            [],
            [dict(specimen_id=i, kind="render", pixels="pixel") for i in (1, 2)],
        )
        self.assertEqual(g[1], g[2])

    def test_taxon(self):
        for name in ("Xylaria sp.", "--", "Unknown sp", "", "xx", "Russula a complex"):
            self.assertFalse(binomial(name))
        self.assertTrue(binomial("Russula japonica"))

    def test_split_reproducible_and_complete(self):
        rows, names = toy()
        main = eligible(rows)
        self.assertEqual(len(main), 6)
        split = make_split(main, 571)
        self.assertEqual(split, make_split(main[::-1], 571))
        for name in names:
            self.assertEqual({split[r["group"]] for r in main if r["label"] == name}, {"A", "B"})
        with self.assertRaises(ValueError):
            make_split(rows, 1)

    def test_leakage(self):
        rows, names = toy()
        self.assertEqual(validate(rows, names)["identities"], 9)
        for attr in ("group", "sha256", "specimen", "pixels", "path", "id"):
            bad = copy.deepcopy(rows)
            bad[0][attr] = bad[1][attr]
            with self.subTest(attr=attr), self.assertRaises(ValueError):
                validate(bad, names)

    def test_species_holdout_leak(self):
        rows, names = toy()
        rows[-1]["label"] = names[0]
        with self.assertRaises(ValueError):
            validate(rows, names)
        rows[-1]["label"] = rows[-2]["label"]
        with self.assertRaises(ValueError):
            validate(rows, names)

    def test_render_cross_fold(self):
        rows, names = toy()
        rows.append(
            dict(rows[0], kind="render", side="B", id="ren", path="ren", pixels="ren", sha256="ren")
        )
        with self.assertRaises(ValueError):
            validate(rows, names)

    def test_train_sampling(self):
        rows, _ = toy()
        fit = [x for x in rows if x["side"] == "A"]
        extra = [dict(x, kind="render") for x in fit]
        order = schedule(fit, extra, 71, 104)
        self.assertEqual(order[:22], schedule(fit, extra, 71, 22))
        self.assertEqual(sum(x["kind"] == "render" for x in order), 26)
        self.assertEqual(set(x["group"] for x in fit), set(x["group"] for x in order))


class TestFiles(unittest.TestCase):
    def test_portable_windows_and_posix(self):
        self.assertEqual(portable(r"D:\原数据\raw\photos\甲\1.JPG"), "raw/photos/甲/1.JPG")
        self.assertEqual(portable("/root/renders/2/b.png"), "renders/2/b.png")
        with self.assertRaises(ValueError):
            under(ROOT, "../bad")
        with self.assertRaises(ValueError):
            portable("raw/../../outside")
        with self.assertRaises(ValueError):
            portable("abc.jpg")

    def test_unicode_path_and_corruption(self):
        with tempfile.TemporaryDirectory(prefix="野生菌 临时 ") as tmp:
            root = Path(tmp)
            p = root / "样本 a.png"
            Image.new("RGB", (200, 130), color=(12, 89, 42)).save(p)
            item = image_record(root, p.name, "photo")
            self.assertEqual(item["width"], 200)
            save(root / "SHA256SUMS.json", file_index(root))
            self.assertEqual(verify_index(root), 1)
            p.write_bytes(b"broken")
            with self.assertRaises(ValueError):
                verify_index(root)
            with self.assertRaises(OSError):
                image_record(root, p.name, "photo")

    def test_model_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "w"
            f.write_bytes(b"hello")
            meta = dict(size=5, lfs=dict(sha256=hashlib.sha256(b"hello").hexdigest()))
            self.assertTrue(matches(f, meta))
            f.write_bytes(b"Hello")
            self.assertFalse(matches(f, meta))

    def test_both_configurations(self):
        self.assertEqual(load_config("configs/laptop_2b.yaml")["size"], 2)
        self.assertEqual(load_config("configs/workstation_8b.yaml")["size"], 8)


class TestMeasures(unittest.TestCase):
    def test_confusion_and_macro(self):
        result = classification(["a", "a", "b"], [[0.95, 0.05], [0.2, 0.8], [0.3, 0.7]], ["a", "b"])
        self.assertEqual(result["confusion"], [[1, 1], [0, 1]])
        self.assertAlmostEqual(result["macro_f1"], 2 / 3)
        self.assertEqual(result["top3"], 1.0)

    def test_nan_and_invalid(self):
        with self.assertRaises(ValueError):
            softmax([[1, np.nan]])
        with self.assertRaises(ValueError):
            classification(["a"], [[1, 1]], ["a", "b"])
        with self.assertRaises(ValueError):
            calibrate([])
        with self.assertRaises(ValueError):
            calibrate([[0.1, 0.9]], 1.0)

    def test_groupwise(self):
        rows = [dict(group=1, truth="a", probs=p, fold="A") for p in [[0.4, 0.6], [0.8, 0.2]]]
        self.assertTrue(np.allclose(grouping(rows)[0]["probs"], [0.6, 0.4]))
        rows[-1]["fold"] = "B"
        with self.assertRaises(ValueError):
            grouping(rows)

    def test_threshold_ties_and_small_val(self):
        for confidence in [[0.8] * 10, [0.7] * 9 + [0.9], [0.5] * 4, [0.7] * 6 + [0.9] * 2 + [0.8] * 2]:
            p = [[s, 1 - s] for s in confidence]
            t = calibrate(p)
            self.assertLessEqual(sum(max(z) >= t for z in p), len(p) // 10)
            result = decisions([dict(fold="A", probs=v) for v in p], ["a", "b"], {"A": t}, False)
            self.assertLessEqual(result["false_accept"], 0.1)


@unittest.skipUnless((ROOT / "artifacts/data/strict.json").exists(), "No real data bundle")
class TestRealData(unittest.TestCase):
    def test_profiles(self):
        root = ROOT / "artifacts/data"
        for p in ("strict", "forest", "mixed"):
            meta = load_set(root, p, False)
            for name in ("A", "B"):
                fit, extra, validation = split_rows(meta, name, "M2")
                train_ids = {r["group"] for r in fit + extra}
                self.assertTrue(
                    all(r["group"] not in train_ids for rows in validation.values() for r in rows)
                )
                self.assertTrue(all(r["kind"] == "photo" for rows in validation.values() for r in rows))
                self.assertFalse(split_rows(meta, name, "M1")[1])
            self.assertEqual(meta["manifest_id"], digest(meta["rows"]))
        data = load_set(root, "smoke")
        self.assertEqual(len([r for r in data["rows"] if r["use"] == "fit"]), 16)
        self.assertEqual(len(data["labels"]), 4)
