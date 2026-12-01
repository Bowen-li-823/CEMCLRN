"""Server-side retraining job (what the dashboard's "Start retraining" button runs).

1. rebuild the dataset: seed dataset(s) + human-verified phone images from the database
2. train + evaluate the requested model(s)
3. register them as new versions (phones pick up the new mobile model on next launch)

Seed datasets can be passed with --source or set once in the SEED_SOURCES env var, e.g.
    SEED_SOURCES="realwaste:/home/me/datasets/RealWaste"
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import settings  # noqa: E402
from training import prepare_dataset, train  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", action="append", default=[])
    ap.add_argument("--kinds", nargs="+", default=["mobile"])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--ft-epochs", type=int, default=3)
    ap.add_argument("--pseudo-threshold", type=float, default=None)
    args = ap.parse_args(argv)

    try:  # fail fast, before touching any data
        import tensorflow  # noqa: F401
    except ImportError:
        sys.exit("TensorFlow is not installed on this machine (needs Python 3.10-3.12 + "
                 "`pip install -r requirements-ml.txt`). Train in Colab instead (see README).")
    sources = args.source or [s for s in os.environ.get("SEED_SOURCES", "").split(",") if s.strip()]
    if not sources:
        print("WARNING: no seed dataset given (--source or SEED_SOURCES) - training on phone images only.")
    # Separate folder so a retrain never overwrites the dataset you prepared by hand (data/prepared).
    out = settings.DATA_DIR / "retrain_prepared"
    prep = ["--from-db", "--out", str(out), "--overwrite"]
    for s in sources:
        prep += ["--source", s.strip()]
    if args.pseudo_threshold is not None:
        prep += ["--pseudo-threshold", str(args.pseudo_threshold)]
    print("== Step 1/2: preparing dataset", flush=True)
    prepare_dataset.main(prep)

    print("== Step 2/2: training", flush=True)
    train.main(["--data", str(out), "--kinds", *args.kinds, "--epochs", str(args.epochs),
                "--ft-epochs", str(args.ft_epochs), "--register-local"])
    print("== Done. New model version(s) registered and activated.", flush=True)


if __name__ == "__main__":
    main()
