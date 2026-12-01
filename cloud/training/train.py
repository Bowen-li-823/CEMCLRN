"""Train, evaluate and export the two models of the system.

  mobile : MobileNetV2 (small, width multiplier alpha) -> TensorFlow.js graph model (float16) for the phone
  server : EfficientNetV2-S (larger, more accurate)    -> Keras model used by the cloud /api/classify endpoint

Both use ImageNet transfer learning: (1) train a new classification head on a frozen backbone,
(2) fine-tune the top of the backbone with a small learning rate. Models take raw RGB pixels
(0-255, resized to IMG_SIZE x IMG_SIZE) - normalisation is built into the model, so the phone,
the server and training all feed the same input.

Examples
    python -m training.train --data ../data/prepared --kinds mobile server --register-local
    python -m training.train --data prepared --kinds mobile --upload https://<server> --token <ADMIN_TOKEN>
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

CLOUD_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLOUD_DIR))
from app import settings  # noqa: E402

SERVER_BACKBONES = ("efficientnetv2s", "efficientnetv2b0", "efficientnetb0", "efficientnetb3")


# ----------------------------------------------------------------------------- data
def load_splits(data_dir: Path, labels: list[str], img_size: int, batch: int):
    import tensorflow as tf
    out = {}
    for split in ("train", "val", "test"):
        n = sum(1 for _ in (data_dir / split).rglob("*.*"))
        if n == 0:
            sys.exit(f"Split '{split}' in {data_dir} is empty. Add more data (prepare_dataset.py).")
        out[split] = tf.keras.utils.image_dataset_from_directory(
            data_dir / split, labels="inferred", label_mode="int", class_names=labels,
            image_size=(img_size, img_size), batch_size=batch, shuffle=(split == "train"), seed=42,
        )
    return out


def augment(ds):
    import tensorflow as tf
    from tensorflow.keras import layers
    aug = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.12),
        layers.RandomContrast(0.15),
    ])
    return ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)


def class_weights(data_dir: Path, labels: list[str]) -> dict[int, float]:
    counts = [sum(1 for _ in (data_dir / "train" / c).glob("*.*")) for c in labels]
    total, k = sum(counts), sum(1 for c in counts if c)
    return {i: (total / (k * c) if c else 1.0) for i, c in enumerate(counts)}


# ----------------------------------------------------------------------------- models
def build_model(kind: str, n_classes: int, img_size: int, alpha: float, backbone: str):
    import tensorflow as tf
    from tensorflow.keras import layers
    inp = tf.keras.Input((img_size, img_size, 3), name="image")
    shape = (img_size, img_size, 3)
    if kind == "mobile":
        base = tf.keras.applications.MobileNetV2(input_shape=shape, alpha=alpha, include_top=False, weights="imagenet")
        x = layers.Rescaling(1 / 127.5, offset=-1)(inp)  # MobileNetV2 expects [-1, 1]
        name, dropout = f"MobileNetV2 (alpha={alpha})", 0.2
    else:
        ctor = {
            "efficientnetv2s": tf.keras.applications.EfficientNetV2S,
            "efficientnetv2b0": tf.keras.applications.EfficientNetV2B0,
            "efficientnetb0": tf.keras.applications.EfficientNetB0,
            "efficientnetb3": tf.keras.applications.EfficientNetB3,
        }[backbone]
        base = ctor(input_shape=shape, include_top=False, weights="imagenet")  # has built-in preprocessing
        x = inp
        name, dropout = backbone, 0.3
    base.trainable = False
    x = base(x, training=False)  # keep BatchNorm in inference mode, also during fine-tuning
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(n_classes, activation="softmax", name="probs")(x)
    return tf.keras.Model(inp, out), base, name


def fit(model, base, ds, cw, epochs: int, ft_epochs: int, ft_fraction: float):
    import tensorflow as tf
    cbs = [tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
           tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2)]
    history = {}
    model.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
    h = model.fit(ds["train_aug"], validation_data=ds["val"], epochs=epochs, class_weight=cw, callbacks=cbs)
    history["head"] = h.history
    if ft_epochs > 0:
        base.trainable = True
        cut = int(len(base.layers) * (1 - ft_fraction))
        for i, layer in enumerate(base.layers):
            layer.trainable = i >= cut and not isinstance(layer, tf.keras.layers.BatchNormalization)
        model.compile(tf.keras.optimizers.Adam(1e-5), "sparse_categorical_crossentropy", metrics=["accuracy"])
        h = model.fit(ds["train_aug"], validation_data=ds["val"], epochs=ft_epochs, class_weight=cw, callbacks=cbs)
        history["finetune"] = h.history
    return history


# ----------------------------------------------------------------------------- evaluation
def evaluate(model, test_ds, labels: list[str], out_dir: Path) -> dict:
    import tensorflow as tf
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    y_true = np.concatenate([y.numpy() for _, y in test_ds])
    probs = model.predict(test_ds, verbose=0)
    y_pred = probs.argmax(1)
    idx = list(range(len(labels)))
    m = {
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=idx, zero_division=0)),
        "per_class": classification_report(y_true, y_pred, labels=idx, target_names=labels,
                                           output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=idx).tolist(),
    }
    # Accuracy per data source (public seed dataset vs. images collected by phones)
    sources = [Path(p).name.split("__")[0] for p in test_ds.file_paths]
    m["per_source_accuracy"] = {
        s: float(np.mean([t == p for t, p, src in zip(y_true, y_pred, sources) if src == s]))
        for s in sorted(set(sources))
    }
    # Single-image latency on this machine (phone latency is measured in the app itself)
    x = tf.zeros((1, *model.input_shape[1:]))
    for _ in range(5):
        model(x, training=False)
    t = time.perf_counter()
    for _ in range(50):
        model(x, training=False)
    m["latency_ms"] = (time.perf_counter() - t) / 50 * 1000
    m["latency_device"] = "GPU" if tf.config.list_physical_devices("GPU") else "CPU"
    m["params"] = int(model.count_params())
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cm = np.array(m["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(idx, labels, rotation=45, ha="right")
        ax.set_yticks(idx, labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        for i in idx:
            for j in idx:
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_title(f"Test accuracy {m['test_accuracy']:.3f}")
        fig.tight_layout()
        fig.savefig(out_dir / "confusion_matrix.png", dpi=160)
        plt.close(fig)
    except Exception as e:  # plotting is optional
        print("confusion matrix plot skipped:", e)
    return m


# ----------------------------------------------------------------------------- export
def export_tfjs(model, img_size: int, out_dir: Path, work: Path) -> bool:
    """Keras -> SavedModel (explicit signature) -> TF.js graph model with float16 weights."""
    import tensorflow as tf

    class Exportable(tf.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        @tf.function(input_signature=[tf.TensorSpec([None, img_size, img_size, 3], tf.float32, name="image")])
        def serve(self, image):
            return {"probs": self.m(image, training=False)}

    sm_dir = work / "saved_model"
    try:
        module = Exportable(model)
        tf.saved_model.save(module, str(sm_dir), signatures={"serving_default": module.serve})
    except Exception as e:  # fall back to Keras' own exporter (also creates 'serving_default')
        print("tf.saved_model.save failed, trying model.export():", e)
        shutil.rmtree(sm_dir, ignore_errors=True)
        try:
            model.export(str(sm_dir))
        except Exception as e2:
            print("SavedModel export failed:", e2)
            return False
    exe = shutil.which("tensorflowjs_converter")
    if not exe:
        print("\n!! tensorflowjs_converter not found. Install it with `pip install tensorflowjs` and run:\n"
              f"   tensorflowjs_converter --input_format=tf_saved_model --output_format=tfjs_graph_model "
              f"--quantize_float16=* {sm_dir} {out_dir}\n")
        return False
    cmd = [exe, "--input_format=tf_saved_model", "--output_format=tfjs_graph_model",
           "--signature_name=serving_default", "--saved_model_tags=serve", "--quantize_float16=*",
           str(sm_dir), str(out_dir)]
    print("$", " ".join(cmd))
    return subprocess.run(cmd).returncode == 0


def dir_size_mb(p: Path) -> float:
    files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
    return sum(f.stat().st_size for f in files) / 1e6


# ----------------------------------------------------------------------------- registry
def upload(model_dir: Path, kind: str, url: str, token: str) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in model_dir.rglob("*"):
            if f.is_file():
                z.write(f, f.relative_to(model_dir).as_posix())
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{kind}.zip\"\r\n"
            "Content-Type: application/zip\r\n\r\n").encode() + buf.getvalue() + \
           f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"activate\"\r\n\r\ntrue\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(f"{url.rstrip('/')}/api/models/{kind}", data=body, method="POST", headers={
        "Content-Type": f"multipart/form-data; boundary={boundary}", "X-Admin-Token": token})
    with urllib.request.urlopen(req, timeout=300) as r:
        print("uploaded:", r.read().decode())


def register_local(model_dir: Path, kind: str) -> None:
    from app.db import Database
    from app.model_registry import install_model_dir
    settings.ensure_dirs()
    info = install_model_dir(model_dir, kind, Database(settings.DB_PATH), settings.MODELS_DIR)
    print(f"registered {kind} model v{info['version']} -> {settings.MODELS_DIR / info['path']}")


# ----------------------------------------------------------------------------- main
def train_one(kind: str, args, labels: list[str], ds, cw, stats: dict) -> Path | None:
    import tensorflow as tf
    run_dir = Path(args.out) / f"{kind}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    model_dir = run_dir / kind
    model_dir.mkdir(parents=True, exist_ok=True)
    model, base, backbone = build_model(kind, len(labels), args.img_size, args.mobile_alpha, args.server_backbone)
    print(f"\n=== Training {kind} model: {backbone}, {model.count_params():,} params ===")
    t0 = time.time()
    epochs = args.epochs if kind == "mobile" else args.server_epochs or args.epochs
    history = fit(model, base, ds, cw, epochs, args.ft_epochs, args.ft_fraction)
    train_seconds = time.time() - t0

    metrics = evaluate(model, ds["test"], labels, model_dir)
    metrics.update(train_seconds=round(train_seconds, 1), train_images=stats.get("train"),
                   val_images=stats.get("val"), test_images=stats.get("test"),
                   best_val_accuracy=float(max(v for h in history.values() for v in h.get("val_accuracy", [0]))))

    if kind == "server":
        model.save(model_dir / "model.keras")
        metrics["size_mb"] = dir_size_mb(model_dir / "model.keras")
    else:
        model.save(run_dir / "mobile_model.keras")  # keep a Keras copy for later re-export
        if not export_tfjs(model, args.img_size, model_dir, run_dir):
            print(f"Mobile model NOT exported to TF.js; fix the converter and re-run. Keras copy in {run_dir}")
            return None
        metrics["size_mb"] = dir_size_mb(model_dir / "model.json") + sum(
            dir_size_mb(f) for f in model_dir.glob("*.bin"))

    metadata = {"kind": kind, "labels": labels, "img_size": args.img_size, "backbone": backbone,
                "input": "RGB float32 in [0,255], bilinear resize to img_size x img_size (no crop)",
                "created_at": datetime.now(timezone.utc).isoformat(), "tf_version": tf.__version__}
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (run_dir / "history.json").write_text(json.dumps(history, indent=2, default=float))
    print(f"\n{kind}: test acc {metrics['test_accuracy']:.4f}, macro F1 {metrics['test_macro_f1']:.4f}, "
          f"{metrics['latency_ms']:.1f} ms/img ({metrics['latency_device']}), {metrics['size_mb']:.1f} MB")
    print("per source:", metrics["per_source_accuracy"])
    return model_dir


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(settings.DATA_DIR / "prepared"))
    ap.add_argument("--kinds", nargs="+", default=["mobile"], choices=["mobile", "server"])
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=8, help="head-training epochs")
    ap.add_argument("--server-epochs", type=int, default=None, help="override --epochs for the server model")
    ap.add_argument("--ft-epochs", type=int, default=5, help="fine-tuning epochs (0 = skip)")
    ap.add_argument("--ft-fraction", type=float, default=0.3, help="fraction of backbone layers to unfreeze")
    ap.add_argument("--mobile-alpha", type=float, default=0.5, choices=[0.35, 0.5, 0.75, 1.0])
    ap.add_argument("--server-backbone", default="efficientnetv2s", choices=SERVER_BACKBONES)
    ap.add_argument("--out", default=str(CLOUD_DIR.parent / "artifacts"))
    ap.add_argument("--register-local", action="store_true", help="install into this server's model registry")
    ap.add_argument("--upload", metavar="URL", help="upload to a running cloud server (e.g. from Colab)")
    ap.add_argument("--token", default=settings.ADMIN_TOKEN, help="admin token for --upload")
    args = ap.parse_args(argv)

    import tensorflow as tf
    print("TensorFlow", tf.__version__, "| GPUs:", tf.config.list_physical_devices("GPU"))
    data = Path(args.data).expanduser()
    labels = json.loads((data / "labels.json").read_text()) if (data / "labels.json").exists() \
        else settings.load_labels()["classes"]
    stats = {s: sum(1 for _ in (data / s).rglob("*.*")) for s in ("train", "val", "test")}
    print("images:", stats)

    ds = load_splits(data, labels, args.img_size, args.batch)
    ds["train_aug"] = augment(ds["train"]).prefetch(tf.data.AUTOTUNE)
    ds["val"] = ds["val"].cache().prefetch(tf.data.AUTOTUNE)
    cw = class_weights(data, labels)

    for kind in args.kinds:
        model_dir = train_one(kind, args, labels, ds, cw, stats)
        if model_dir is None:
            continue
        if args.register_local:
            register_local(model_dir, kind)
        if args.upload:
            upload(model_dir, kind, args.upload, args.token)
        print(f"artifacts: {model_dir.parent}")


if __name__ == "__main__":
    main()
