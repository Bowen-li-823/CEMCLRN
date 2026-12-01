"""Cloud-side (Tier 2) inference with the larger 'server' model.

TensorFlow is imported lazily so the API still runs (ingest, dashboard, registry)
on machines without TensorFlow; the /api/classify endpoint then returns 503.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from .db import Database


class ServerClassifier:
    def __init__(self, db: Database, models_dir: Path):
        self.db = db
        self.models_dir = models_dir
        self._lock = threading.Lock()
        self._model = None
        self._meta: dict = {}
        self._version: Optional[int] = None
        try:
            import tensorflow as tf  # noqa: F401
            self.tf_available = True
        except Exception:  # ImportError, or a broken install
            self.tf_available = False

    def _ensure_loaded(self) -> bool:
        if not self.tf_available:
            return False
        active = self.db.active_model("server")
        if not active:
            return False
        if active["version"] != self._version:  # new model was activated -> hot reload
            import tensorflow as tf
            path = self.models_dir / active["path"] / "model.keras"
            self._model = tf.keras.models.load_model(path, compile=False)
            self._meta = active["metadata"]
            self._version = active["version"]
        return True

    @property
    def available(self) -> bool:
        return self.tf_available and self.db.active_model("server") is not None

    def predict(self, img: Image.Image) -> Optional[dict]:
        with self._lock:
            if not self._ensure_loaded():
                return None
            size = int(self._meta.get("img_size", 224))
            x = np.asarray(img.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32)[None]
            probs = self._model.predict(x, verbose=0)[0]
            labels = self._meta["labels"]
            i = int(np.argmax(probs))
            return {
                "label": labels[i],
                "confidence": float(probs[i]),
                "probs": {l: float(p) for l, p in zip(labels, probs)},
                "model_version": f"server-v{self._version}",
            }
