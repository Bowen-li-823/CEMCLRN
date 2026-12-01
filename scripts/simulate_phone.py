"""Simulate phones uploading detections, to fill the dashboard or load-test the cloud tier.

Uploads random images from a folder laid out as <folder>/<class>/*.jpg (e.g. data/prepared/test)
with synthetic phone predictions spread over the last N days. Device ids start with "sim-"
so simulated traffic is easy to tell apart. Do NOT report simulated numbers as field results.

    python scripts/simulate_phone.py --server http://localhost:8000 --images data/prepared/test --n 150
Standard library only.
"""
import argparse
import json
import random
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path


def multipart(fields: dict, file_field: str, file_path: Path):
    boundary = uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        if v is None:
            continue
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{file_path.name}"\r\n'
                 "Content-Type: image/jpeg\r\n\r\n".encode() + file_path.read_bytes() + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--images", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--accuracy", type=float, default=0.85, help="simulated phone accuracy")
    ap.add_argument("--label-rate", type=float, default=0.4, help="fraction of uploads the user confirms")
    ap.add_argument("--devices", type=int, default=3)
    args = ap.parse_args()

    root = Path(args.images)
    pool = [(p, p.parent.name) for p in root.glob("*/*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if not pool:
        raise SystemExit(f"No images under {root}/<class>/")
    classes = sorted({c for _, c in pool})
    now = datetime.now(timezone.utc)
    ok = fail = 0
    t0 = time.time()
    for i in range(args.n):
        path, true = random.choice(pool)
        correct = random.random() < args.accuracy
        pred = true if correct else random.choice([c for c in classes if c != true] or classes)
        conf = random.uniform(0.62, 0.99) if correct else random.uniform(0.3, 0.75)
        fields = {
            "id": str(uuid.uuid4()), "predicted_label": pred, "confidence": f"{conf:.4f}",
            "latency_ms": f"{max(5, random.gauss(45, 12)):.1f}", "model_version": "mobile-sim",
            "device_id": f"sim-{random.randint(1, args.devices)}",
            "captured_at": (now - timedelta(days=random.uniform(0, args.days))).isoformat(),
            "user_label": true if random.random() < args.label_rate else None,
        }
        body, ctype = multipart(fields, "image", path)
        req = urllib.request.Request(args.server.rstrip("/") + "/api/detections", data=body,
                                     headers={"Content-Type": ctype}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                json.load(r)
                ok += 1
        except urllib.error.HTTPError as e:
            fail += 1
            print("HTTP", e.code, e.read()[:200])
        except urllib.error.URLError as e:
            raise SystemExit(f"Cannot reach server: {e.reason}")
    dt = time.time() - t0
    print(f"SIMULATED uploads: {ok} ok, {fail} failed in {dt:.1f}s ({ok / dt:.1f} req/s)")


if __name__ == "__main__":
    main()
