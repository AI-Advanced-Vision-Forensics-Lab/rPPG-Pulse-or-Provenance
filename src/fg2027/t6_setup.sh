#!/usr/bin/env bash
# t6_setup.sh — T6 second generator: Thin-Plate-Spline Motion Model (Zhao & Zhang, CVPR 2022; the TPSMM method of Celeb-DF++ FR)
# in its OWN environment (tpsmm_python in configs/paths.json; python3.10 venv; nothing installed into the main environment), repo tpsmm_repo,
# VoxCeleb checkpoint vox.pth.tar from the authors' Hugging Face Space. Idempotent; logs to T/q2/setup.log.
set -euo pipefail
# release: locations from configs/paths.json (rppg_paths.py): TPSMM repo, TPSMM interpreter, results root
HERE=$(cd "$(dirname "$0")" && pwd)
read -r TPSMM_REPO TPSMM_PY RESULTS < <(python3 -c "import sys; sys.path.insert(0, '$HERE/..'); import rppg_paths as R; print(R.TPSMM, R.TPSMM_PYTHON, R.RESULTS)")
TPSMM_ENV=$(dirname "$(dirname "$TPSMM_PY")"); export TPSMM_REPO
LOG=$RESULTS/T/q2/setup.log; mkdir -p "$(dirname "$LOG")"; exec >>"$LOG" 2>&1
echo "=== $(date -u) T6 setup start"
[ -x "$TPSMM_PY" ] || python3.10 -m venv "$TPSMM_ENV"
PY=$TPSMM_PY
$PY -m pip install -q --upgrade pip
$PY -c "import torch" 2>/dev/null || $PY -m pip install -q torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu118
$PY -m pip install -q "numpy<2" imageio==2.34.1 imageio-ffmpeg==0.5.1 scikit-image==0.22.0 scipy==1.13.1 pyyaml==6.0.1 tqdm==4.66.4 \
    opencv-python-headless==4.10.0.84 huggingface_hub==0.23.4 matplotlib==3.8.4 pandas==2.2.2
[ -d "$TPSMM_REPO/.git" ] || git clone -q https://github.com/yoyo-nb/Thin-Plate-Spline-Motion-Model.git "$TPSMM_REPO"
echo "TPSMM commit $(git -C "$TPSMM_REPO" rev-parse HEAD)"
mkdir -p "$TPSMM_REPO/checkpoints"
[ -s "$TPSMM_REPO/checkpoints/vox.pth.tar" ] || $PY - <<'PYEOF'
from huggingface_hub import hf_hub_download
import shutil, os
p = hf_hub_download(repo_id="CVPR/Image-Animation-using-Thin-Plate-Spline-Motion-Model", repo_type="space", filename="checkpoints/vox.pth.tar")
shutil.copy(p, os.path.join(os.environ["TPSMM_REPO"], "checkpoints", "vox.pth.tar")); print("checkpoint", os.path.getsize(p))
PYEOF
$PY -c "import torch, imageio, skimage, yaml; print('torch', torch.__version__, torch.cuda.is_available())"
md5sum "$TPSMM_REPO/checkpoints/vox.pth.tar"
echo "=== $(date -u) T6 setup done"
