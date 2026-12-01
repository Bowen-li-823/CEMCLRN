"""Unit tests for storage + model registry (standard library only).

    cd cloud && python -m unittest discover -s tests -v
"""
import io
import json
import sys
import tempfile
import unittest
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.db import Database, normalize_ts  # noqa: E402
from app.model_registry import install_model_dir, safe_extract_zip  # noqa: E402

C2B = {"glass": "recyclable", "metal": "recyclable", "organic": "compostable",
       "paper": "recyclable", "plastic": "recyclable", "residual": "residual"}


def det(i, pred="plastic", conf=0.9, **kw):
    return {"id": f"det-{i:06d}", "predicted_label": pred, "confidence": conf,
            "image_path": f"images/x/{i}.jpg", "latency_ms": 40.0 + i, "device_id": "phone-a", **kw}


class DetectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Database(Path(self.tmp.name) / "t.db")

    def tearDown(self):
        self.tmp.cleanup()

    def test_insert_is_idempotent(self):
        self.assertTrue(self.db.insert_detection(det(1)))
        self.assertFalse(self.db.insert_detection(det(1, pred="metal")))  # retry with same id
        self.assertEqual(self.db.get_detection("det-000001")["predicted_label"], "plastic")

    def test_labels_and_training_samples(self):
        self.db.insert_detection(det(1))
        self.db.insert_detection(det(2, server_label="metal", server_confidence=0.95))
        self.db.insert_detection(det(3, server_label="glass", server_confidence=0.5))
        self.assertTrue(self.db.set_user_label("det-000001", "paper", by="phone"))
        self.assertFalse(self.db.set_user_label("missing-id", "paper"))
        self.assertEqual([s["label"] for s in self.db.training_samples()], ["paper"])
        pseudo = self.db.training_samples(pseudo_threshold=0.9)
        self.assertEqual(sorted((s["label"], s["source"]) for s in pseudo), [("metal", "pseudo"), ("paper", "user")])
        self.assertEqual(len(self.db.list_detections("unlabeled")), 2)

    def test_stats(self):
        self.db.insert_detection(det(1, pred="plastic", conf=0.9, user_label="plastic"))
        self.db.insert_detection(det(2, pred="plastic", conf=0.4, user_label="organic",
                                     server_label="organic", server_confidence=0.8))
        self.db.insert_detection(det(3, pred="organic", conf=0.95))
        old = (datetime.now(timezone.utc) - timedelta(days=40)).isoformat()
        self.db.insert_detection(det(4, created_at=old))  # outside the window
        s = self.db.stats(14, C2B, 0.6)
        self.assertEqual(s["total"], 3)
        self.assertEqual(s["labeled"], 2)
        self.assertEqual(s["by_class"], {"plastic": 1, "organic": 2})  # user label overrides phone
        self.assertEqual(s["by_bin"], {"recyclable": 1, "compostable": 2})
        self.assertAlmostEqual(s["field_accuracy_mobile"], 0.5)
        self.assertAlmostEqual(s["field_accuracy_server"], 1.0)
        self.assertAlmostEqual(s["mobile_server_agreement"], 0.0)
        self.assertAlmostEqual(s["low_confidence_rate"], 1 / 3)
        self.assertEqual(sum(sum(v.values()) for v in s["daily"].values()), 3)

    def test_normalize_ts(self):
        self.assertTrue(normalize_ts("2026-11-30T10:00:00Z").startswith("2026-11-30T10:00:00"))
        future = (datetime.now(timezone.utc) + timedelta(days=2)).isoformat()
        self.assertNotEqual(normalize_ts(future)[:10], future[:10])  # clamped to now
        self.assertEqual(len(normalize_ts("garbage")), len(normalize_ts(None)))


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.db = Database(self.root / "t.db")

    def tearDown(self):
        self.tmp.cleanup()

    def make_model(self, name):
        d = self.root / name
        d.mkdir()
        (d / "model.json").write_text("{}")
        (d / "metadata.json").write_text(json.dumps({"labels": ["a", "b"], "img_size": 224}))
        (d / "metrics.json").write_text(json.dumps({"test_accuracy": 0.8}))
        return d

    def test_versions_activate_rollback(self):
        models = self.root / "models"
        v1 = install_model_dir(self.make_model("m1"), "mobile", self.db, models)
        v2 = install_model_dir(self.make_model("m2"), "mobile", self.db, models)
        self.assertEqual((v1["version"], v2["version"]), (1, 2))
        self.assertEqual(self.db.active_model("mobile")["version"], 2)
        self.assertTrue(self.db.activate_model("mobile", 1))  # rollback
        self.assertEqual(self.db.active_model("mobile")["version"], 1)
        self.assertFalse(self.db.activate_model("mobile", 99))
        self.assertTrue((models / "mobile/v2/model.json").exists())
        self.assertEqual(self.db.active_model("mobile")["metrics"]["test_accuracy"], 0.8)

    def test_rejects_incomplete_model(self):
        d = self.root / "bad"
        d.mkdir()
        with self.assertRaises(ValueError):
            install_model_dir(d, "server", self.db, self.root / "models")

    def test_zip_slip_blocked_and_flattening(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("../evil.txt", "x")
        with self.assertRaises(ValueError):
            safe_extract_zip(io.BytesIO(buf.getvalue()), self.root / "out1")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("wrapper/model.json", "{}")
        safe_extract_zip(io.BytesIO(buf.getvalue()), self.root / "out2")
        self.assertTrue((self.root / "out2/model.json").exists())


if __name__ == "__main__":
    unittest.main()
