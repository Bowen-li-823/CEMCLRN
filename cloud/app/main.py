"""Cloud tier (Tier 2) API: ingest, storage, trends, labeling, model registry, retraining.

Run locally:   cd cloud && uvicorn app.main:app --host 0.0.0.0 --port 8000
Dashboard:     http://localhost:8000/dashboard
Phone app:     http://localhost:8000/app/   (needs HTTPS when opened from a phone, see README)
"""
from __future__ import annotations

import hmac
import importlib.util
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel
from starlette.background import BackgroundTask

from . import settings
from .db import Database
from .inference import ServerClassifier
from .model_registry import KINDS, install_model_dir, safe_extract_zip

settings.ensure_dirs()
LABELS = settings.load_labels()
CLASSES: list[str] = LABELS["classes"]
db = Database(settings.DB_PATH)
classifier = ServerClassifier(db, settings.MODELS_DIR)
STATIC_DIR = Path(__file__).parent / "static"
ID_RE = re.compile(r"^[A-Za-z0-9-]{8,64}$")

app = FastAPI(title="Waste Classification Cloud Tier", version="1.0")
app.add_middleware(
    CORSMiddleware, allow_origins=settings.ALLOWED_ORIGINS, allow_methods=["*"], allow_headers=["*"]
)
app.mount("/models", StaticFiles(directory=settings.MODELS_DIR), name="models")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
if settings.MOBILE_DIR.exists():  # serve the phone app from the same origin (simplest HTTPS demo)
    app.mount("/app", StaticFiles(directory=settings.MOBILE_DIR, html=True), name="mobile")


# ---------------------------------------------------------------- helpers
def require_admin(x_admin_token: str = Header(default="")) -> None:
    if not hmac.compare_digest(x_admin_token, settings.ADMIN_TOKEN):
        raise HTTPException(401, "Invalid or missing X-Admin-Token")


def check_label(label: Optional[str], field: str) -> None:
    if label is not None and label not in CLASSES:
        raise HTTPException(422, f"{field} must be one of {CLASSES}")


def bin_info(label: Optional[str]) -> Optional[dict]:
    if not label:
        return None
    key = LABELS["class_to_bin"].get(label, "residual")
    return {"key": key, **LABELS["bins"][key]}


def read_image(data: bytes) -> Image.Image:
    if len(data) > settings.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Image larger than {settings.MAX_UPLOAD_MB} MB")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(422, "File is not a valid image")
    return ImageOps.exif_transpose(img).convert("RGB")


def public_detection(d: dict) -> dict:
    d = dict(d)
    d["image_url"] = f"/api/images/{d['id']}"
    d["final_label"] = d.get("user_label") or d.get("server_label") or d["predicted_label"]
    d["bin"] = bin_info(d["final_label"])
    d.pop("image_path", None)
    return d


# ---------------------------------------------------------------- pages
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/dashboard")


@app.get("/dashboard", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC_DIR / "dashboard.html")


@app.get("/label", include_in_schema=False)
def label_page():
    return FileResponse(STATIC_DIR / "label.html")


# ---------------------------------------------------------------- config / health
@app.get("/api/health")
def health():
    return {"status": "ok", "time": datetime.now(timezone.utc).isoformat(),
            "server_model_available": classifier.available}


@app.get("/api/config")
def config():
    mob, srv = db.active_model("mobile"), db.active_model("server")
    return {**LABELS,
            "active_models": {"mobile": mob and mob["version"], "server": srv and srv["version"]},
            "server_model_available": classifier.available}


# ---------------------------------------------------------------- ingest (Tier 1 -> Tier 2)
@app.post("/api/detections")
def create_detection(
    image: UploadFile = File(...),
    predicted_label: str = Form(...),
    confidence: float = Form(...),
    id: Optional[str] = Form(None),
    latency_ms: Optional[float] = Form(None),
    model_version: Optional[str] = Form(None),
    device_id: Optional[str] = Form(None),
    user_label: Optional[str] = Form(None),
    captured_at: Optional[str] = Form(None),
    request_server: bool = Form(False),
):
    check_label(predicted_label, "predicted_label")
    check_label(user_label or None, "user_label")
    if not 0.0 <= confidence <= 1.0:
        raise HTTPException(422, "confidence must be between 0 and 1")
    det_id = id or str(uuid.uuid4())
    if not ID_RE.match(det_id):
        raise HTTPException(422, "id must be 8-64 chars of letters, digits or '-'")

    existing = db.get_detection(det_id)
    if existing:  # phone retried an upload that already succeeded -> idempotent
        return {"duplicate": True, **public_detection(existing)}

    img = read_image(image.file.read())
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    rel = Path("images") / day / f"{det_id}.jpg"
    (settings.DATA_DIR / rel).parent.mkdir(parents=True, exist_ok=True)
    stored = img.copy()
    stored.thumbnail((settings.STORE_MAX_SIDE, settings.STORE_MAX_SIDE))
    stored.save(settings.DATA_DIR / rel, "JPEG", quality=90)

    record = {
        "id": det_id, "created_at": captured_at, "device_id": device_id,
        "predicted_label": predicted_label, "confidence": confidence, "latency_ms": latency_ms,
        "model_version": model_version, "user_label": user_label or None, "image_path": rel.as_posix(),
    }
    # Hybrid inference: escalate uncertain phone predictions to the bigger cloud model.
    if request_server or confidence < LABELS["low_confidence_threshold"]:
        pred = classifier.predict(img)
        if pred:
            record.update(server_label=pred["label"], server_confidence=pred["confidence"],
                          server_model_version=pred["model_version"])
    db.insert_detection(record)
    return {"duplicate": False, **public_detection(db.get_detection(det_id))}


class LabelUpdate(BaseModel):
    user_label: Optional[str] = None
    labeled_by: str = "phone"


@app.patch("/api/detections/{det_id}")
def update_label(det_id: str, body: LabelUpdate, x_admin_token: str = Header(default="")):
    check_label(body.user_label, "user_label")
    if body.labeled_by == "admin":
        require_admin(x_admin_token)
    if not db.set_user_label(det_id, body.user_label, by=body.labeled_by):
        raise HTTPException(404, "Detection not found")
    return public_detection(db.get_detection(det_id))


@app.get("/api/detections")
def list_detections(status: str = "all", limit: int = 50, offset: int = 0):
    if status not in ("all", "labeled", "unlabeled"):
        raise HTTPException(422, "status must be all|labeled|unlabeled")
    return [public_detection(d) for d in db.list_detections(status, min(limit, 200), max(offset, 0))]


@app.get("/api/images/{det_id}")
def get_image(det_id: str):
    d = db.get_detection(det_id)
    if not d:
        raise HTTPException(404, "Not found")
    path = (settings.DATA_DIR / d["image_path"]).resolve()
    if not str(path).startswith(str(settings.DATA_DIR)) or not path.exists():
        raise HTTPException(404, "Image missing")
    return FileResponse(path, media_type="image/jpeg")


@app.post("/api/classify")
def classify(image: UploadFile = File(...)):
    """Cloud second opinion with the larger server model."""
    pred = classifier.predict(read_image(image.file.read()))
    if pred is None:
        raise HTTPException(503, "No server model available (train one or install TensorFlow)")
    return {**pred, "bin": bin_info(pred["label"])}


# ---------------------------------------------------------------- monitoring
@app.get("/api/stats")
def stats(days: int = 14):
    s = db.stats(max(1, min(days, 365)), LABELS["class_to_bin"], LABELS["low_confidence_threshold"])
    s["classes"] = CLASSES
    return s


# ---------------------------------------------------------------- model registry
@app.get("/api/models")
def list_models():
    return db.list_models()


@app.get("/api/models/{kind}/latest")
def latest_model(kind: str):
    if kind not in KINDS:
        raise HTTPException(404, "Unknown model kind")
    m = db.active_model(kind)
    if not m:
        raise HTTPException(404, f"No active {kind} model yet. Train one first.")
    entry = "model.json" if kind == "mobile" else "model.keras"
    return {"kind": kind, "version": m["version"], "model_url": f"/models/{m['path']}/{entry}",
            "labels": m["metadata"].get("labels", CLASSES), "img_size": m["metadata"].get("img_size", 224),
            "metrics": m["metrics"], "created_at": m["created_at"]}


@app.post("/api/models/{kind}", dependencies=[Depends(require_admin)])
def upload_model(kind: str, file: UploadFile = File(...), activate: bool = Form(True)):
    """Upload a zipped model folder produced by training/train.py (e.g. from Google Colab)."""
    if kind not in KINDS:
        raise HTTPException(404, "Unknown model kind")
    tmp = Path(tempfile.mkdtemp())
    try:
        zpath = tmp / "upload.zip"
        with open(zpath, "wb") as f:
            shutil.copyfileobj(file.file, f)
        try:
            safe_extract_zip(zpath, tmp / "model")
            return install_model_dir(tmp / "model", kind, db, settings.MODELS_DIR, activate=activate, move=True)
        except (ValueError, zipfile.BadZipFile) as e:
            raise HTTPException(422, str(e))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@app.post("/api/models/{kind}/{version}/activate", dependencies=[Depends(require_admin)])
def activate_model(kind: str, version: int):
    """Switch the deployed model (also used for rollback)."""
    if not db.activate_model(kind, version):
        raise HTTPException(404, "Model version not found")
    return {"kind": kind, "active_version": version}


# ---------------------------------------------------------------- dataset export & retraining
@app.get("/api/export/dataset", dependencies=[Depends(require_admin)])
def export_dataset(pseudo_threshold: Optional[float] = None):
    """Zip of verified images as <label>/<id>.jpg, for training elsewhere (e.g. Colab GPU)."""
    samples = db.training_samples(pseudo_threshold)
    fd, name = tempfile.mkstemp(suffix=".zip")
    os.close(fd)
    with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
        for s in samples:
            p = settings.DATA_DIR / s["image_path"]
            if p.exists() and s["label"] in CLASSES:
                z.write(p, f"{s['label']}/{s['source']}_{s['id']}.jpg")
    return FileResponse(name, filename="field_dataset.zip", media_type="application/zip",
                        background=BackgroundTask(os.unlink, name))


_train_lock = threading.Lock()
_train_proc: Optional[subprocess.Popen] = None
TRAIN_LOG = settings.DATA_DIR / "train.log"


class RetrainRequest(BaseModel):
    kinds: list[str] = ["mobile"]
    epochs: int = 5
    seed_dirs: list[str] = []          # e.g. ["realwaste:/datasets/RealWaste"]
    pseudo_threshold: Optional[float] = None


@app.post("/api/retrain", dependencies=[Depends(require_admin)])
def retrain(req: RetrainRequest):
    """Kick off prepare_dataset + train on this server (needs TensorFlow installed here)."""
    global _train_proc
    if importlib.util.find_spec("tensorflow") is None:
        raise HTTPException(503, "TensorFlow is not installed on this server, so it cannot retrain. "
                                 "Train in Google Colab and upload the model instead (see README).")
    with _train_lock:
        if _train_proc and _train_proc.poll() is None:
            raise HTTPException(409, "Training already running")
        kinds = [k for k in req.kinds if k in KINDS] or ["mobile"]
        cmd = [sys.executable, "-m", "training.retrain", "--epochs", str(req.epochs), "--kinds", *kinds]
        for s in req.seed_dirs:
            cmd += ["--source", s]
        if req.pseudo_threshold is not None:
            cmd += ["--pseudo-threshold", str(req.pseudo_threshold)]
        log = open(TRAIN_LOG, "w", encoding="utf-8")
        _train_proc = subprocess.Popen(cmd, cwd=Path(__file__).resolve().parents[1], stdout=log,
                                       stderr=subprocess.STDOUT, env={**os.environ, "DATA_DIR": str(settings.DATA_DIR)})
    return {"started": True, "cmd": cmd}


@app.get("/api/retrain/status")
def retrain_status():
    running = bool(_train_proc and _train_proc.poll() is None)
    tail = TRAIN_LOG.read_text(encoding="utf-8", errors="replace")[-3000:] if TRAIN_LOG.exists() else ""
    return {"running": running, "returncode": None if running or not _train_proc else _train_proc.returncode,
            "log_tail": tail}
