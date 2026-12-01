"""Runtime configuration, read from environment variables (12-factor style)."""
import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.environ.get("DATA_DIR", REPO_ROOT / "data")).resolve()
IMAGES_DIR = DATA_DIR / "images"
MODELS_DIR = DATA_DIR / "models"
DB_PATH = DATA_DIR / "waste.db"

LABELS_PATH = Path(os.environ.get("LABELS_PATH", REPO_ROOT / "shared" / "labels.json"))
MOBILE_DIR = Path(os.environ.get("MOBILE_DIR", REPO_ROOT / "mobile"))

# Change this before deploying anywhere public!
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "change-me")
ALLOWED_ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",")]
MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", "5"))
STORE_MAX_SIDE = int(os.environ.get("STORE_MAX_SIDE", "512"))  # downscale stored images


def load_labels() -> dict:
    with open(LABELS_PATH, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["low_confidence_threshold"] = float(
        os.environ.get("LOW_CONF_THRESHOLD", cfg.get("low_confidence_threshold", 0.6))
    )
    return cfg


def ensure_dirs() -> None:
    for d in (DATA_DIR, IMAGES_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)
