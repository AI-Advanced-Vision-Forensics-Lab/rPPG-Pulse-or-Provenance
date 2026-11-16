"""
rppg_paths.py - the single place where machine-specific locations are set.

Values come from the JSON file named by the RPPG_CONFIG environment variable, or from configs/paths.json in the repository
root if that file exists. Missing keys fall back to the placeholder defaults below. Standard library only, so the scripts that
run in the separate LivePortrait / TPSMM environments can import it too.
"""

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

DEFAULTS = {
    "data_root": "/path/to/data",                       # contains Celeb-DF-v3/ (Celeb-DF++), FaceForensics++/, waveforms/, ...
    "results_root": "",                                 # empty: <data_root>/results/fg2027
    "python": "",                                       # interpreter for pipeline jobs; empty: the running interpreter
    "rhythmformer_repo": "/path/to/RhythmFormer",
    "liveportrait_repo": "/path/to/LivePortrait",
    "tpsmm_repo": "/path/to/TPSMM",
    "tpsmm_python": "/path/to/envs/tpsmm/bin/python",
    "deepfakeson_phys_repo": "/path/to/DeepFakesON-Phys",
    "bucket": "",                                       # optional gs:// destination for result uploads; empty: no upload
}


def _load():
    cfg = dict(DEFAULTS)
    f = os.environ.get("RPPG_CONFIG") or (REPO / "configs" / "paths.json")
    if Path(f).exists():
        cfg.update({k: v for k, v in json.loads(Path(f).read_text()).items() if not k.startswith("_")})
    return cfg


CFG = _load()
DATA = Path(CFG["data_root"])
RESULTS = Path(CFG["results_root"]) if CFG["results_root"] else DATA / "results" / "fg2027"
SRC = REPO / "src"
PYTHON = CFG["python"] or sys.executable
RHYTHMFORMER = Path(CFG["rhythmformer_repo"])
LIVEPORTRAIT = Path(CFG["liveportrait_repo"])
TPSMM = Path(CFG["tpsmm_repo"])
TPSMM_PYTHON = CFG["tpsmm_python"]
DFPHYS = Path(CFG["deepfakeson_phys_repo"])
BUCKET = CFG["bucket"]

if __name__ == "__main__":
    for k in ("DATA", "RESULTS", "SRC", "PYTHON", "RHYTHMFORMER", "LIVEPORTRAIT", "TPSMM", "TPSMM_PYTHON", "DFPHYS", "BUCKET"):
        print(f"{k:13s} {globals()[k]}")
