#!/usr/bin/env python3
"""
u5_ckpt.py — U5: find a working TPSMM VoxCeleb checkpoint (runs in the TPSMM environment). Sources, in order (the official README links
first, <tpsmm_repo>/README.md lines 26–28):
  1 Google Drive folder 1pNDo1ODQIb5HVObRtCmubqJikmR7VVLT (gdown --folder; gdown installed into the TPSMM environment only)
  2 Yandex Disk public key https://disk.yandex.com/d/bWopgbGj1ZUV1w (public download API, file vox.pth.tar)
  3 Hugging Face: models and Spaces whose id matches thin-plate / tpsmm / tps, any file named vox*.pth.tar
  (Baidu Yun needs its client — not usable here.)
Every candidate is verified by TPSMM's own demo.load_checkpoints(config/vox-256.yaml) plus one forward pass on a dummy frame pair;
the first that passes is copied to <tpsmm_repo>/checkpoints/vox.pth.tar. Stops at --deadline (ISO UTC). Every source tried is logged
to T/q2/u5_sources.csv.  Exit 0 = a verified checkpoint is in place, 1 = none found.
"""
import argparse, csv, json, os, shutil, subprocess, sys, tempfile, urllib.parse, urllib.request
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import rppg_paths as RP   # release: paths from configs/paths.json
TPS = str(RP.TPSMM); DST = os.path.join(TPS, "checkpoints", "vox.pth.tar")
LOG = str(RP.RESULTS / "T" / "q2" / "u5_sources.csv")
ap = argparse.ArgumentParser(); ap.add_argument("--deadline", required=True); a = ap.parse_args()
deadline = datetime.fromisoformat(a.deadline)
rows = []


def log(src, status, detail=""):
    rows.append(dict(time_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), source=src, status=status, detail=str(detail)[:300]))
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["time_utc", "source", "status", "detail"]); w.writeheader(); w.writerows(rows)
    print(src, status, detail, flush=True)


def verify(path):
    code = f"""
import os, sys, torch, numpy as np
os.chdir({TPS!r}); sys.path.insert(0, {TPS!r})
from demo import load_checkpoints, make_animation
inp, kp, dense, avd = load_checkpoints(config_path='config/vox-256.yaml', checkpoint_path={path!r}, device=torch.device('cuda'))
src = np.random.RandomState(0).rand(256, 256, 3); drv = [src, src]
out = make_animation(src, drv, inp, kp, dense, avd, device=torch.device('cuda'), mode='relative')
assert len(out) == 2 and out[0].shape[:2] == (256, 256); print('VERIFIED')
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    return "VERIFIED" in r.stdout, (r.stderr or r.stdout)[-300:]


def accept(path, src):
    if not path or not os.path.exists(path) or os.path.getsize(path) < 1_000_000: log(src, "no usable file", path); return False
    ok, msg = verify(path)
    if ok:
        os.makedirs(os.path.dirname(DST), exist_ok=True); shutil.copy(path, DST); log(src, "VERIFIED and installed", f"{os.path.getsize(DST)} bytes"); return True
    log(src, "downloaded but failed verification", msg); return False


def left(): return (deadline - datetime.now(timezone.utc)).total_seconds()


if os.path.exists(DST) and os.path.getsize(DST) > 1_000_000 and verify(DST)[0]:
    log(f"existing {DST}", "VERIFIED (already present)"); sys.exit(0)
tmp = tempfile.mkdtemp(prefix="tpsmm_ckpt_")
# 1 Google Drive (official README)
if left() > 0:
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown==5.2.0"], check=True, timeout=600)
        out = os.path.join(tmp, "gdrive")
        subprocess.run([sys.executable, "-m", "gdown", "--folder", "https://drive.google.com/drive/folders/1pNDo1ODQIb5HVObRtCmubqJikmR7VVLT",
                        "-O", out, "--remaining-ok"], timeout=max(60, min(left(), 2400)))
        cands = [os.path.join(d, f) for d, _, fs in os.walk(out) for f in fs if f.startswith("vox") and f.endswith(".pth.tar")]
        log("Google Drive folder (README)", "listed", cands)
        if any(accept(c, f"Google Drive: {os.path.basename(c)}") for c in cands): sys.exit(0)
    except Exception as e:
        log("Google Drive folder (README)", "failed", f"{type(e).__name__}: {e}")
# 2 Yandex Disk (official README)
if left() > 0:
    try:
        q = urllib.parse.urlencode(dict(public_key="https://disk.yandex.com/d/bWopgbGj1ZUV1w", path="/vox.pth.tar"))
        meta = json.load(urllib.request.urlopen(f"https://cloud-api.yandex.net/v1/disk/public/resources/download?{q}", timeout=60))
        out = os.path.join(tmp, "yandex_vox.pth.tar")
        with urllib.request.urlopen(meta["href"], timeout=max(60, min(left(), 2400))) as r, open(out, "wb") as f: shutil.copyfileobj(r, f)
        if accept(out, "Yandex Disk (README)"): sys.exit(0)
    except Exception as e:
        log("Yandex Disk (README)", "failed", f"{type(e).__name__}: {e}")
# 3 Hugging Face search
if left() > 0:
    try:
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi(); repos = []
        for q in ("thin-plate", "thin plate spline", "tpsmm", "Thin-Plate-Spline-Motion-Model"):
            repos += [("model", m.id) for m in api.list_models(search=q, limit=50)]
            repos += [("space", s.id) for s in api.list_spaces(search=q, limit=50)]
        seen = set()
        for rtype, rid in repos:
            if (rtype, rid) in seen or left() <= 0: continue
            seen.add((rtype, rid))
            try:
                files = [f for f in api.list_repo_files(rid, repo_type=rtype) if os.path.basename(f).startswith("vox") and f.endswith(".pth.tar")]
            except Exception as e:
                log(f"HF {rtype} {rid}", "list failed", e); continue
            if not files: log(f"HF {rtype} {rid}", "no vox*.pth.tar"); continue
            for fn in files:
                try:
                    p = hf_hub_download(rid, fn, repo_type=rtype, cache_dir=os.path.join(tmp, "hf"))
                    if accept(p, f"HF {rtype} {rid}/{fn}"): sys.exit(0)
                except Exception as e:
                    log(f"HF {rtype} {rid}/{fn}", "download failed", e)
    except Exception as e:
        log("Hugging Face search", "failed", f"{type(e).__name__}: {e}")
log("all sources", "NO WORKING CHECKPOINT" if left() > 0 else "time box reached")
sys.exit(1)
