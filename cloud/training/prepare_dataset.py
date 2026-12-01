"""Merge public seed datasets + field images collected by phones into one train/val/test folder.

Output layout (what train.py reads):
    OUT/train/<class>/<source>__<name>.jpg
    OUT/val/<class>/...
    OUT/test/<class>/...
    OUT/manifest.csv   (path, class, split, source)
    OUT/stats.json     (counts per split/class/source -> use in the report)

Examples
    # seed data only (first model, before any phone data exists)
    python -m training.prepare_dataset --source realwaste:~/datasets/RealWaste --out ../data/prepared --overwrite

    # seed + human-verified phone images straight from the server database
    python -m training.prepare_dataset --source realwaste:~/datasets/RealWaste --from-db --out ../data/prepared --overwrite

    # in Colab: seed + the zip downloaded from GET /api/export/dataset
    python -m training.prepare_dataset --source realwaste:/content/RealWaste --from-zip field_dataset.zip --out prepared --overwrite
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

CLOUD_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLOUD_DIR))
from app import settings  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def norm(name: str) -> str:
    return re.sub(r"[\s_\-]+", " ", name.strip().lower())


# Map each public dataset's folder names onto our 6 classes. None = skip that folder.
MAPPINGS = {
    # RealWaste (UCI #908, 9 classes, CC BY 4.0)
    "realwaste": {
        "cardboard": "paper", "food organics": "organic", "glass": "glass", "metal": "metal",
        "miscellaneous trash": "residual", "paper": "paper", "plastic": "plastic",
        "textile trash": "residual", "vegetation": "organic",
    },
    # Garbage Classification v2 (Kaggle sumn2u/garbage-classification-v2, 10 classes)
    "garbage": {
        "battery": None,  # special/hazardous waste: not one of our classes (see report, future work)
        "biological": "organic", "cardboard": "paper", "clothes": "residual", "glass": "glass",
        "metal": "metal", "paper": "paper", "plastic": "plastic", "shoes": "residual", "trash": "residual",
    },
    # TrashNet (Yang & Thung, 6 classes; has no organic class)
    "trashnet": {
        "cardboard": "paper", "glass": "glass", "metal": "metal", "paper": "paper",
        "plastic": "plastic", "trash": "residual",
    },
}


def collect_folder_source(kind: str, root: Path, classes: list[str]) -> list[tuple[Path, str, str]]:
    """Return (image_path, our_class, source_tag) for a dataset laid out as root/<folder>/<images>."""
    if not root.is_dir():
        sys.exit(f"Dataset folder not found: {root}")
    mapping = MAPPINGS.get(kind, {c: c for c in classes})  # 'generic' = folders already named like our classes
    items, skipped = [], Counter()
    for sub in sorted(p for p in root.rglob("*") if p.is_dir()):
        target = mapping.get(norm(sub.name), "__unknown__")
        files = [f for f in sub.iterdir() if f.suffix.lower() in IMG_EXT]
        if not files:
            continue
        if target in classes:
            items += [(f, target, kind) for f in files]
        else:
            skipped[sub.name] += len(files)
    for name, n in skipped.items():
        print(f"  [{kind}] skipped folder '{name}' ({n} images): not mapped to a class")
    return items


def collect_from_db(classes: list[str], pseudo_threshold: float | None) -> list[tuple[Path, str, str]]:
    from app.db import Database
    if not settings.DB_PATH.exists():
        print(f"  [db] no database at {settings.DB_PATH} yet (no phone uploads) - skipping")
        return []
    db = Database(settings.DB_PATH)
    items = []
    for s in db.training_samples(pseudo_threshold):
        p = settings.DATA_DIR / s["image_path"]
        if p.exists() and s["label"] in classes:
            items.append((p, s["label"], "field" if s["source"] == "user" else "pseudo"))
    return items


def stratified_split(items, ratios, seed):
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for it in items:
        by_class[it[1]].append(it)
    out = []
    for cls, lst in by_class.items():
        rng.shuffle(lst)
        n = len(lst)
        n_test = max(1, round(n * ratios[2])) if n >= 3 else 0
        n_val = max(1, round(n * ratios[1])) if n >= 3 else 0
        for i, it in enumerate(lst):
            split = "test" if i < n_test else "val" if i < n_test + n_val else "train"
            out.append((*it, split))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", action="append", default=[],
                    help="KIND:PATH, KIND in realwaste|garbage|trashnet|generic (repeatable)")
    ap.add_argument("--from-db", action="store_true", help="add human-verified phone images from the server DB")
    ap.add_argument("--from-zip", help="add images from a zip exported by GET /api/export/dataset")
    ap.add_argument("--pseudo-threshold", type=float, default=None,
                    help="with --from-db: also use cloud pseudo-labels with confidence >= this")
    ap.add_argument("--out", default=str(settings.DATA_DIR / "prepared"))
    ap.add_argument("--split", type=float, nargs=3, default=[0.7, 0.15, 0.15], metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--max-per-class", type=int, default=None, help="cap images per class per source (faster runs)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    classes = settings.load_labels()["classes"]
    out = Path(args.out).expanduser()
    if out.exists():
        if not args.overwrite:
            sys.exit(f"{out} exists. Use --overwrite to rebuild it.")
        shutil.rmtree(out)

    items: list[tuple[Path, str, str]] = []
    for spec in args.source:
        kind, _, path = spec.partition(":")
        if kind not in (*MAPPINGS, "generic") or not path:
            sys.exit(f"Bad --source '{spec}'. Use KIND:PATH with KIND in {list(MAPPINGS) + ['generic']}")
        items += collect_folder_source(kind, Path(path).expanduser(), classes)
    tmpdir = None
    if args.from_zip:
        tmpdir = Path(tempfile.mkdtemp())
        with zipfile.ZipFile(args.from_zip) as z:
            z.extractall(tmpdir)
        items += [(p, c, "field") for p, c, _ in collect_folder_source("generic", tmpdir, classes)]
    if args.from_db:
        items += collect_from_db(classes, args.pseudo_threshold)
    if not items:
        sys.exit("No images found. Give at least one --source, --from-db or --from-zip.")

    if args.max_per_class:
        rng = random.Random(args.seed)
        groups = defaultdict(list)
        for it in items:
            groups[(it[1], it[2])].append(it)
        items = [it for g in groups.values() for it in rng.sample(g, min(len(g), args.max_per_class))]

    rows = stratified_split(items, args.split, args.seed)
    for split in ("train", "val", "test"):
        for c in classes:  # create every class folder so class indices stay fixed
            (out / split / c).mkdir(parents=True, exist_ok=True)

    counts = defaultdict(Counter)
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "class", "split", "source", "original"])
        for i, (src, cls, source, split) in enumerate(rows):
            dst = out / split / cls / f"{source}__{i:06d}{src.suffix.lower()}"
            shutil.copy2(src, dst)
            w.writerow([dst.relative_to(out).as_posix(), cls, split, source, str(src)])
            counts[split][cls] += 1
            counts["source"][source] += 1
    if tmpdir:
        shutil.rmtree(tmpdir, ignore_errors=True)

    stats = {"classes": classes, "total": len(rows),
             "per_split": {s: dict(counts[s]) for s in ("train", "val", "test")},
             "per_source": dict(counts["source"])}
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (out / "labels.json").write_text(json.dumps(classes), encoding="utf-8")

    print(f"\nWrote {len(rows)} images to {out}")
    print(f"{'class':<10}" + "".join(f"{s:>8}" for s in ("train", "val", "test")))
    for c in classes:
        print(f"{c:<10}" + "".join(f"{counts[s][c]:>8}" for s in ("train", "val", "test")))
    print("sources:", dict(counts["source"]))
    empty = [c for c in classes if counts["train"][c] == 0]
    if empty:
        print(f"WARNING: no training images for {empty}. The model cannot learn these classes.")
    return out


if __name__ == "__main__":
    main()
