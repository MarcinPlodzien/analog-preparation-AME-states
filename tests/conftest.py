"""pytest configuration: CPU-only JAX and import paths for ameq/ and verify/stored_data/."""
import os
import sys

os.environ["JAX_PLATFORMS"] = "cpu"          # CPU only
ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, os.path.join(ROOT, "verify", "stored_data")):
    if p not in sys.path:
        sys.path.insert(0, p)
