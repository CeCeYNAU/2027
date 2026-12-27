"""Photo reviews preserve their original label and cannot silently drift to other input files."""

import unittest

import numpy as np

from fungi.data.assignment import cases, verify_holds
from fungi.io import ROOT, read


class TestAssignments(unittest.TestCase):
    def setUp(self):
        self.photos = [
            dict(unit_id=str(i), specimen_id=1 if i < 5 else 2, sha256=f"{i:064x}", path=f"{i}.jpg")
            for i in range(10)
        ]
        self.spec = {1: dict(scientific="A a", name_cn="甲"), 2: dict(scientific="B b", name_cn="乙")}
        self.groups = {1: 1, 2: 2}
        self.decision = dict(id="0", specimen=1, sha256="0" * 64, reason="编号待核")
        self.sim = np.full((10, 10), 0.15)
        self.sim[:5, :5] = self.sim[5:, 5:] = 0.7
        self.sim[0, 5:] = self.sim[5:, 0] = 0.9
        np.fill_diagonal(self.sim, 1.0)

    def test_query_excludes_self(self):
        rows = cases(self.photos, self.sim, self.groups, self.spec, {})
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual((r["specimen"], r["other"], r["status"]), (1, 2, "保留待查"))
        self.assertAlmostEqual(r["gap"], 0.2)
        self.assertEqual(self.photos[0]["specimen_id"], 1)
        self.sim[0, 9] = 0.2
        self.assertEqual(cases(self.photos, self.sim, self.groups, self.spec, {}), [])

    def test_review_is_explicit(self):
        holds = verify_holds(self.photos, [self.decision])
        self.assertEqual(
            cases(self.photos, self.sim, self.groups, self.spec, holds)[0]["status"], "暂时隔离"
        )
        self.assertEqual(verify_holds(self.photos, []), {})
        self.assertEqual(
            cases(self.photos, self.sim, {1: 1, 2: 1}, self.spec, {})[0]["status"], "已同组"
        )

    def test_invalid_or_stale_review(self):
        for record in [dict(sha256="1" * 64), dict(id="999"), dict(specimen=2), dict(reason="")]:
            with self.assertRaises(ValueError):
                verify_holds(self.photos, [{**self.decision, **record}])
        with self.assertRaises(ValueError):
            verify_holds(self.photos, [self.decision, self.decision])

    @unittest.skipUnless((ROOT / "artifacts/data/sources.json").exists(), "No packaged dataset")
    def test_exclusion_applies_to_all_sides_and_feature_index(self):
        root = ROOT / "artifacts/data"
        meta = read(root / "sources.json")
        blocked = {r["id"] for r in meta["photo_holds"]}
        forbidden = {r["sha256"] for r in meta["photo_holds"]}
        self.assertFalse(blocked.intersection(read(root / "feature_ids.json")))
        self.assertFalse(forbidden.intersection(read(root / "SHA256SUMS.json").values()))
        for profile in ("strict", "forest", "mixed", "smoke"):
            rows = read(root / (profile + ".json"))["rows"]
            self.assertFalse(any(r["id"] in blocked or r["sha256"] in forbidden for r in rows))
