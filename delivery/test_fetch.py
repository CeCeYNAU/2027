"""Small, offline checks for the workstation downloader. Run unittest discover -s delivery."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import fetch


def sha(value):
    return hashlib.sha256(value).hexdigest()


class DownloadTests(unittest.TestCase):
    raw = b"abcdefghijkl"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.spec = dict(
            name="file.bin",
            bytes=len(self.raw),
            urls=["https://github.com/test"],
            sha256=sha(self.raw),
            blocks=[sha(self.raw[i : i + 4]) for i in range(0, len(self.raw), 4)],
        )
        self.partial = self.root / "file.bin.partial"
        self.target = self.root / "file.bin"

    def run_download(self, reader):
        with patch.object(fetch, "obtain", side_effect=reader), patch.object(fetch.time, "sleep"):
            fetch.fetch_group("test", [(self.root, self.spec)], 4, 2, lambda msg: None)

    def test_new_and_cached(self):
        self.run_download(lambda url, start, length, total: self.raw[start : start + length])
        self.assertEqual(self.target.read_bytes(), self.raw)
        self.assertFalse(self.partial.exists())
        self.run_download(lambda *args: self.fail("Unexpected network access"))

    def test_repairs_only_unverified_blocks(self):
        self.partial.write_bytes(b"abcd____ijkl")
        called = []

        def obtain(url, start, length, total):
            called.append((start, length))
            return self.raw[start : start + length]

        self.run_download(obtain)
        self.assertEqual(called, [(4, 4)])
        self.assertEqual(self.target.read_bytes(), self.raw)

    def test_bad_response_never_becomes_a_final_file(self):
        with self.assertRaises(RuntimeError):
            self.run_download(lambda *args: b"xxxx")
        self.assertFalse(self.target.exists())
        self.assertTrue(self.partial.exists())

    def test_preserve_existing_mismatch(self):
        self.target.write_bytes(b"unrelated")
        with self.assertRaises(ValueError):
            self.run_download(lambda *args: self.fail("Unexpected network access"))
        self.assertEqual(self.target.read_bytes(), b"unrelated")

    def test_no_path_traversal(self):
        self.spec["name"] = "../other.bin"
        with self.assertRaises(ValueError):
            fetch.plan_file(self.root, self.spec, 4)

    def test_manifest(self):
        cfg = json.loads(fetch.MANIFEST.read_bytes())
        self.assertEqual(len(cfg["data"]["parts"]), 41)
        self.assertEqual(sum(p["bytes"] - 28 for p in cfg["data"]["parts"]), cfg["data"]["bytes"])
        self.assertEqual(len(cfg["wheels"]), 33)
        self.assertEqual(len(cfg["source"]), 74)
        self.assertEqual(len(cfg["decrypt"]), 3)
        self.assertEqual(sum(p["name"].endswith(".safetensors") for p in cfg["model"]), 4)
        for f in cfg["wheels"] + cfg["model"] + cfg["decrypt"]:
            self.assertTrue(all(url.startswith("https://") for url in f["urls"]))
            self.assertTrue(
                all(fetch.urllib.parse.urlsplit(url).netloc in fetch.HOSTS for url in f["urls"])
            )
            self.assertEqual(
                len(f.get("blocks", [f["sha256"]])), (f["bytes"] - 1) // cfg["block_size"] + 1
            )

    def test_no_key_stops_before_network(self):
        with (
            self.assertRaisesRegex(ValueError, "Missing 32-byte key"),
            patch.object(fetch, "fetch_group") as group,
        ):
            fetch.dataset(self.root, json.loads(fetch.MANIFEST.read_bytes()), 2, print)
        group.assert_not_called()


if __name__ == "__main__":
    unittest.main()
