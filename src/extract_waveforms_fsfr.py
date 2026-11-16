#!/usr/bin/env python3
"""
extract_waveforms_fsfr.py — rPPG waveform extraction for FaceSwap and FaceReenact.

Same pipeline as extract_waveforms.py:
  - RhythmFormer (UBFC_cross), BlazeFace 1.5x bbox, 128x128, global z-score
  - 160-frame linspace resampling for short videos, else first 160 frames
  - One waveform per video (no sliding window)

Video ID format: {Method}__{stem}  e.g. BlendFace__id0_id16_0001
Output:
  data/waveforms/FaceSwap/{video_id}.npy
  data/waveforms/FaceReenact/{video_id}.npy
Manifest: data/fsfr_manifest.csv
Failures: data/waveforms/fsfr_extraction_failures.log

Resumable: skips already-extracted video_ids found in manifest.
"""

import csv
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch

import rppg_paths as RP   # release: paths from configs/paths.json
DATA_ROOT  = RP.DATA
REPO_DIR   = RP.RHYTHMFORMER
N_FRAMES   = 160
SIZE       = 128
EXPAND     = 1.5
MIN_FRAMES = 60


# ── RhythmFormer ──────────────────────────────────────────────────────────────

def load_rhythmformer(device):
    weights = REPO_DIR / "PreTrainedModels" / "UBFC_cross_RhythmFormer.pth"
    assert REPO_DIR.exists(), f"Repo not found: {REPO_DIR}"
    assert weights.exists(), f"Weights not found: {weights}"
    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))
    from neural_methods.model.RhythmFormer import RhythmFormer
    model = RhythmFormer()
    try:
        state = torch.load(weights, map_location="cpu", weights_only=True)
    except Exception:
        state = torch.load(weights, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {k.replace("module.", "", 1): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not missing and not unexpected, f"State dict mismatch"
    model = model.to(device).eval()
    print(f"  RhythmFormer loaded on {device} | "
          f"{sum(p.numel() for p in model.parameters())/1e6:.2f}M params")
    return model


def load_face_detector():
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    model_path = DATA_ROOT / "blaze_face_short_range.tflite"
    if not model_path.exists():
        url = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
               "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite")
        print("  Downloading BlazeFace model...")
        urllib.request.urlretrieve(url, model_path)
    return mp_vision.FaceDetector.create_from_options(
        mp_vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            min_detection_confidence=0.5,
        )
    )


# ── Video → waveform ──────────────────────────────────────────────────────────

def extract_waveform(video_path, face_detector, rhythmformer, device):
    """Extract 160-dim rPPG waveform from a fake video. No sliding window."""
    import mediapipe as mp

    cap      = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open {video_path.name}")

    # Read only as many frames as needed (early stop for speed on long videos)
    n_native = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n_native < MIN_FRAMES:
        cap.release()
        raise ValueError(f"Too short: {n_native} frames")

    max_read = N_FRAMES if n_native >= N_FRAMES else n_native
    frames   = []
    for _ in range(max_read + 10):   # +10 for imprecise frame counts
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()

    n_actual = len(frames)
    if n_actual < MIN_FRAMES:
        raise ValueError(f"Too short after read: {n_actual} frames")

    if n_actual < N_FRAMES:
        idx    = np.linspace(0, n_actual - 1, N_FRAMES).round().astype(int)
        frames = [frames[i] for i in idx]
    else:
        frames = frames[:N_FRAMES]

    # Face detection on first 30 frames
    bbox = None
    for frame in frames[:30]:
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        result = face_detector.detect(mp_img)
        if not result.detections:
            continue
        det  = max(result.detections, key=lambda d: d.categories[0].score)
        bb   = det.bounding_box
        h, w = frame.shape[:2]
        cx   = bb.origin_x + bb.width  / 2
        cy   = bb.origin_y + bb.height / 2
        side = max(bb.width, bb.height) * EXPAND
        x1   = int(max(0, cx - side / 2))
        y1   = int(max(0, cy - side / 2))
        x2   = int(min(w,  cx + side / 2))
        y2   = int(min(h,  cy + side / 2))
        bbox = (x1, y1, x2, y2)
        break

    if bbox is None:
        raise ValueError("No face detected in first 30 frames")

    x1, y1, x2, y2 = bbox
    crops = np.stack([
        cv2.resize(f[y1:y2, x1:x2], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        for f in frames
    ]).astype(np.float32)

    mean, std = crops.mean(), crops.std()
    if std < 1e-6:
        raise ValueError("Degenerate crop (constant pixels)")
    crops = (crops - mean) / std

    tensor = (torch.from_numpy(crops)
              .permute(0, 3, 1, 2)
              .unsqueeze(0)
              .contiguous()
              .to(device))

    with torch.no_grad():
        waveform = rhythmformer(tensor).squeeze(0).cpu().numpy()
    return waveform.astype(np.float32)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    video_root = DATA_ROOT / "videos"
    wave_root  = DATA_ROOT / "waveforms"
    manifest_path = DATA_ROOT / "fsfr_manifest.csv"
    fail_log_path = wave_root / "fsfr_extraction_failures.log"

    print("=" * 65)
    print("  rPPG WAVEFORM EXTRACTION — FaceSwap & FaceReenact")
    print("=" * 65)
    print(f"  Device: {device}")

    # Output dirs
    (wave_root / "FaceSwap").mkdir(parents=True, exist_ok=True)
    (wave_root / "FaceReenact").mkdir(parents=True, exist_ok=True)

    # Load models
    print("\n  Loading models...")
    rhythmformer  = load_rhythmformer(device)
    face_detector = load_face_detector()

    # Build job list: (category, method, video_path, video_id, out_path)
    CATEGORIES = {
        "FaceSwap":    video_root / "FaceSwap",
        "FaceReenact": video_root / "FaceReenact",
    }
    jobs = []
    for cat, cat_dir in CATEGORIES.items():
        for method_dir in sorted(cat_dir.iterdir()):
            if not method_dir.is_dir():
                continue
            method = method_dir.name
            for vp in sorted(method_dir.glob("*.mp4")):
                vid_id   = f"{method}__{vp.stem}"
                out_path = wave_root / cat / f"{vid_id}.npy"
                jobs.append((cat, method, vp, vid_id, out_path))

    print(f"\n  Total jobs: {len(jobs)}")

    # Load manifest to resume
    done = set()
    manifest_rows = []
    if manifest_path.exists():
        with open(manifest_path) as f:
            for row in csv.DictReader(f):
                manifest_rows.append(row)
                if row["status"] == "ok":
                    done.add(row["video_id"])
        print(f"  Already done: {len(done)}  |  Remaining: {len(jobs)-len(done)}")

    # Extraction
    fieldnames = ["video_id", "class", "category", "method", "status", "error"]
    t0 = time.time()
    n_ok   = {"FaceSwap": 0, "FaceReenact": 0}
    n_fail = {"FaceSwap": 0, "FaceReenact": 0}
    new_rows = []

    with open(fail_log_path, "a") as flog:
        for i, (cat, method, vp, vid_id, out_path) in enumerate(jobs):
            if vid_id in done:
                n_ok[cat] += 1
                continue

            try:
                if not out_path.exists():
                    w = extract_waveform(vp, face_detector, rhythmformer, device)
                    np.save(out_path, w)
                new_rows.append({
                    "video_id": vid_id, "class": "fake",
                    "category": cat, "method": method,
                    "status": "ok", "error": "",
                })
                n_ok[cat] += 1
                done.add(vid_id)
            except Exception as e:
                msg = str(e)[:200]
                new_rows.append({
                    "video_id": vid_id, "class": "fake",
                    "category": cat, "method": method,
                    "status": "fail", "error": msg,
                })
                flog.write(f"{vid_id}\t{msg}\n")
                n_fail[cat] += 1

            processed = sum(n_ok.values()) + sum(n_fail.values())
            if processed % 100 == 0 or processed == 1:
                elapsed = time.time() - t0
                rate    = processed / elapsed
                remaining = (len(jobs) - len(done)) / max(rate, 1e-6)
                print(f"  [{processed:>5}/{len(jobs)}] "
                      f"FS ok={n_ok['FaceSwap']} fail={n_fail['FaceSwap']} | "
                      f"FR ok={n_ok['FaceReenact']} fail={n_fail['FaceReenact']} | "
                      f"{rate:.1f} v/s | ETA {remaining/60:.0f} min")

            # Flush manifest every 200 videos
            if len(new_rows) >= 200:
                manifest_rows.extend(new_rows)
                new_rows = []
                with open(manifest_path, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fieldnames)
                    w.writeheader(); w.writerows(manifest_rows)

    # Final flush
    manifest_rows.extend(new_rows)
    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(manifest_rows)

    elapsed = time.time() - t0
    print(f"\n{'='*65}")
    print(f"  EXTRACTION COMPLETE  ({elapsed/60:.1f} min)")
    print(f"{'='*65}")
    print(f"  FaceSwap:    {n_ok['FaceSwap']} ok,    {n_fail['FaceSwap']} fail")
    print(f"  FaceReenact: {n_ok['FaceReenact']} ok, {n_fail['FaceReenact']} fail")
    print(f"  Manifest:    {manifest_path}")
    print(f"  Failures:    {fail_log_path}")


if __name__ == "__main__":
    main()
