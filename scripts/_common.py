"""Shared helpers for the scripts: CPU-only JAX, import path, output folder, matplotlib style."""
import os
import sys

os.environ["JAX_PLATFORMS"] = "cpu"          # CPU only; set before jax is imported

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

DATA_DIR = os.path.join(ROOT, "data")
DERIVED_DIR = os.path.join(DATA_DIR, "derived")


def output_dir(path=None):
    """Output folder (default outputs/), created if needed."""
    folder = path or os.path.join(ROOT, "outputs")
    os.makedirs(folder, exist_ok=True)
    return folder


def add_output_argument(ap):
    ap.add_argument("--out", default=None, help="output folder (default: outputs/)")


def derived_output_path(subfolder, overwrite, out):
    """Where a regeneration script writes: data/derived/<name> with --overwrite, else <out>/<name>."""
    return os.path.join(DERIVED_DIR, subfolder) if overwrite else os.path.join(output_dir(out), subfolder)


def pyplot_with_agg_backend():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt
