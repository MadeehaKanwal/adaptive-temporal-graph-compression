"""Single output root for every pipeline stage (added for the public repository).

All generated files go under OUT = <repo>/<$EGCN_OUT>, default <repo>/outputs. The research workspace
used the name `outputs_v2`; only the directory name differs, the files written are the same.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / (os.environ.get("EGCN_OUT") or "outputs")
