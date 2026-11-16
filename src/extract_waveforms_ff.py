#!/usr/bin/env python3
"""
extract_waveforms_ff.py — rPPG waveform extraction for FaceForensics++.

Same pipeline as extract_waveforms_fsfr.py:
  - RhythmFormer (UBFC_cross), BlazeFace 1.5x bbox, 128x128, global z-score
  - 160-frame linspace resampling for short videos, else first 160 frames
  - Fake videos: one waveform per video
  - Real (original) videos: stride-60 sliding windows → multiple waveforms

NOTE: Actual video paths on disk are:
  original: FaceForensics++/original/original_sequences/youtube/c23/videos/
  fakes:    FaceForensics++/{Method}/manipulated_sequences/{Method}/c23/videos/

Video ID format:
  Real:  original__{stem}_w{k}   e.g. original__000_w0
  Fake:  {Method}__{stem}        e.g. Deepfakes__000_003

Output:
  data/waveforms/FaceForensics++/original/{video_id}.npy
  data/waveforms/FaceForensics++/{Method}/{video_id}.npy
Failures: data/waveforms/ff_extraction_failures.log
Resumable: skips already-extracted video_ids.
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
FF_ROOT    = DATA_ROOT / "FaceForensics++"
REPO_DIR   = RP.RHYTHMFORMER
WAVE_ROOT  = DATA_ROOT / "waveforms" / "FaceForensics++"

N_FRAMES   = 160
SIZE       = 128
EXPAND     = 1.5
MIN_FRAMES = 60
STRIDE     = 60

# Actual subdirectory layout produced by face_forensics.py downloader
SUBSET_PATHS = {
    "original":       FF_ROOT / "original/original_sequences/youtube/c23/videos",
    "Deepfakes":      FF_ROOT / "Deepfakes/manipulated_sequences/Deepfakes/c23/videos",
    "Face2Face":      FF_ROOT / "Face2Face/manipulated_sequences/Face2Face/c23/videos",
    "FaceSwap":       FF_ROOT / "FaceSwap/manipulated_sequences/FaceSwap/c23/videos",
    "FaceShifter":    FF_ROOT / "FaceShifter/manipulated_sequences/FaceShifter/c23/videos",
    "NeuralTextures": FF_ROOT / "NeuralTextures/manipulated_sequences/NeuralTextures/c23/videos",
}


# ── Models ────────────────────────────────────────────────────────────────────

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
    assert not missing and not unexpected, "State dict mismatch"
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


# ── Core extraction ───────────────────────────────────────────────────────────

def frames_to_waveform(frames, face_detector, rhythmformer, device):
    """Convert a list of 160 RGB frames to a 160-dim rPPG waveform."""
    import mediapipe as mp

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


def read_video_frames(video_path, max_frames=None):
    """Read all (or up to max_frames) frames from a video. Returns list of RGB arrays."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open {video_path.name}")
    n_native = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit = max_frames if max_frames else n_native + 10
    frames = []
    for _ in range(limit + 10):
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames, n_native


def extract_fake_waveform(video_path, face_detector, rhythmformer, device):
    """One waveform per fake video."""
    frames, n_native = read_video_frames(video_path, max_frames=N_FRAMES)
    n = len(frames)
    if n < MIN_FRAMES:
        raise ValueError(f"Too short: {n} frames")
    if n < N_FRAMES:
        idx    = np.linspace(0, n - 1, N_FRAMES).round().astype(int)
        frames = [frames[i] for i in idx]
    else:
        frames = frames[:N_FRAMES]
    return frames_to_waveform(frames, face_detector, rhythmformer, device)


# Cache: keep last 2 real videos in RAM to avoid re-reading for each window
_real_cache: dict = {}

def extract_real_window(video_path, start, face_detector, rhythmformer, device):
    """Extract one stride-60 window from a real video, using RAM cache."""
    key = str(video_path)
    if key not in _real_cache:
        all_frames, _ = read_video_frames(video_path)
        _real_cache[key] = all_frames
        if len(_real_cache) > 2:
            del _real_cache[next(iter(_real_cache))]

    all_frames = _real_cache[key]
    window = all_frames[start:start + N_FRAMES]
    if len(window) < MIN_FRAMES:
        raise ValueError(f"Window too short: {len(window)}")
    if len(window) < N_FRAMES:
        idx    = np.linspace(0, len(window) - 1, N_FRAMES).round().astype(int)
        window = [window[i] for i in idx]
    return frames_to_waveform(window, face_detector, rhythmformer, device)


# ── Job builders ──────────────────────────────────────────────────────────────

def build_fake_jobs():
    jobs = []
    for method in ["Deepfakes", "Face2Face", "FaceSwap", "FaceShifter", "NeuralTextures"]:
        vdir = SUBSET_PATHS[method]
        out_dir = WAVE_ROOT / method
        out_dir.mkdir(parents=True, exist_ok=True)
        for vp in sorted(vdir.glob("*.mp4")):
            vid_id   = f"{method}__{vp.stem}"
            out_path = out_dir / f"{vid_id}.npy"
            jobs.append({
                "type": "fake", "subset": method, "video_path": vp,
                "video_id": vid_id, "out_path": out_path,
            })
    return jobs


def build_real_jobs():
    jobs = []
    vdir    = SUBSET_PATHS["original"]
    out_dir = WAVE_ROOT / "original"
    out_dir.mkdir(parents=True, exist_ok=True)
    for vp in sorted(vdir.glob("*.mp4")):
        cap      = cv2.VideoCapture(str(vp))
        n_native = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if n_native < MIN_FRAMES:
            continue
        max_start = max(1, n_native - N_FRAMES + 1)
        starts    = list(range(0, max_start, STRIDE))
        for k, start in enumerate(starts):
            vid_id   = f"original__{vp.stem}_w{k}"
            out_path = out_dir / f"{vid_id}.npy"
            jobs.append({
                "type": "real", "subset": "original", "video_path": vp,
                "start": start, "video_id": vid_id, "out_path": out_path,
            })
    return jobs


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fail_log_path = WAVE_ROOT / "ff_extraction_failures.log"
    WAVE_ROOT.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("  rPPG WAVEFORM EXTRACTION — FaceForensics++")
    print("=" * 65)
    print(f"  Device: {device}")

    print("\n  Loading models...")
    rhythmformer  = load_rhythmformer(device)
    face_detector = load_face_detector()

    fake_jobs = build_fake_jobs()
    real_jobs = build_real_jobs()
    all_jobs  = fake_jobs + real_jobs

    print(f"  Fake jobs: {len(fake_jobs)}")
    print(f"  Real jobs: {len(real_jobs)} (stride-60 windows from 1000 videos)")
    print(f"  Total:     {len(all_jobs)}")

    # Resume: find already-extracted .npy files
    done = set()
    for subset in ["original", "Deepfakes", "Face2Face", "FaceSwap", "FaceShifter", "NeuralTextures"]:
        d = WAVE_ROOT / subset
        if d.exists():
            for f in d.glob("*.npy"):
                done.add(f.stem)

    remaining = [j for j in all_jobs if j["video_id"] not in done]
    print(f"  Already done: {len(done)}  |  Remaining: {len(remaining)}")

    n_ok   = {s: 0 for s in ["original", "Deepfakes", "Face2Face", "FaceSwap", "FaceShifter", "NeuralTextures"]}
    n_fail = {s: 0 for s in n_ok}

    # Pre-fill counts for already-done jobs
    for j in all_jobs:
        if j["video_id"] in done:
            n_ok[j["subset"]] += 1

    t0 = time.time()
    processed = len(done)

    with open(fail_log_path, "a") as flog:
        for job in remaining:
            vid_id   = job["video_id"]
            subset   = job["subset"]
            out_path = job["out_path"]

            try:
                if job["type"] == "fake":
                    w = extract_fake_waveform(job["video_path"], face_detector, rhythmformer, device)
                else:
                    w = extract_real_window(job["video_path"], job["start"], face_detector, rhythmformer, device)
                np.save(out_path, w)
                n_ok[subset] += 1
                done.add(vid_id)
            except Exception as e:
                msg = str(e)[:200]
                flog.write(f"{vid_id}\t{msg}\n")
                n_fail[subset] += 1

            processed += 1
            if processed % 100 == 0 or processed == 1:
                elapsed   = time.time() - t0
                total_ok  = sum(n_ok.values())
                total_fail = sum(n_fail.values())
                rate      = max(processed, 1) / max(elapsed, 1e-6)
                eta       = (len(all_jobs) - processed) / rate
                print(f"  [{processed:>5}/{len(all_jobs)}] "
                      f"ok={total_ok} fail={total_fail} | "
                      f"{rate:.1f} v/s | ETA {eta/60:.0f} min")

    elapsed = time.time() - t0
    print(f"\n{'='*65}")
    print(f"  EXTRACTION COMPLETE  ({elapsed/60:.1f} min)")
    print(f"{'='*65}")
    print(f"  {'Subset':<16} | {'OK':>5} | {'Failed':>6}")
    print(f"  {'-'*34}")
    for s in ["original", "Deepfakes", "Face2Face", "FaceSwap", "FaceShifter", "NeuralTextures"]:
        print(f"  {s:<16} | {n_ok[s]:>5} | {n_fail[s]:>6}")
    print(f"  Failures log: {fail_log_path}")


if __name__ == "__main__":
    main()
