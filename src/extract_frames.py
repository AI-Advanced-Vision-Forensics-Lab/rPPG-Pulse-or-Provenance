#!/usr/bin/env python3
"""
extract_frames.py — Extract 10 uniformly sampled face-cropped frames per video.

Face detected with MediaPipe BlazeFace (1.5x bbox expansion), cropped to 299x299.
Fallback: center-crop if no face detected on a frame.
Resumable: skips videos where all 10 output JPGs already exist.

Usage:
  python3 src/extract_frames.py [--workers 4]

Output: data/frames/{ff,celeb}/{method}/{stem}_{frame_idx:02d}.jpg
"""

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

import rppg_paths as RP   # release: paths from configs/paths.json
DATA_ROOT  = RP.DATA
FRAME_DIR  = DATA_ROOT / "frames"
TFLITE     = DATA_ROOT / "blaze_face_short_range.tflite"
FAIL_LOG   = FRAME_DIR / "extraction_failures.log"
N_FRAMES   = 10
FACE_SCALE = 1.5
CROP_SIZE  = 299

FF_VIDEO   = DATA_ROOT / "FaceForensics++"
CELEB_ROOT = DATA_ROOT / "Celeb-DF-v3"
CELEB_SYN  = CELEB_ROOT / "Celeb-synthesis"

FF_FAKE_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "FaceShifter", "NeuralTextures"]

TEST_METHODS = [
    ("FaceSwap",    "BlendFace"),    ("FaceSwap",    "GHOST"),
    ("FaceSwap",    "HifiFace"),     ("FaceSwap",    "InSwapper"),
    ("FaceSwap",    "MobileFaceSwap"),("FaceSwap",   "SimSwap"),
    ("FaceSwap",    "UniFace"),      ("FaceReenact", "DaGAN"),
    ("FaceReenact", "FSRT"),         ("FaceReenact", "HyperReenact"),
    ("FaceReenact", "LIA"),          ("FaceReenact", "LivePortrait"),
    ("FaceReenact", "MCNET"),        ("FaceReenact", "TPSMM"),
    ("TalkingFace", "AniTalker"),    ("TalkingFace", "EchoMimic"),
    ("TalkingFace", "EDTalk"),       ("TalkingFace", "FLOAT"),
    ("TalkingFace", "IP_LAP"),       ("TalkingFace", "Real3DPortrait"),
    ("TalkingFace", "SadTalker"),
]

# ── Task list: (src_dir, out_dir, prefix, description) ───────────────────────

def build_tasks():
    tasks = []
    tasks.append((
        FF_VIDEO / "original/original_sequences/youtube/c23/videos",
        FRAME_DIR / "ff/original", "original__", "FF++/original"))
    for m in FF_FAKE_METHODS:
        tasks.append((
            FF_VIDEO / f"{m}/manipulated_sequences/{m}/c23/videos",
            FRAME_DIR / f"ff/{m}", f"{m}__", f"FF++/{m}"))
    tasks.append((
        CELEB_SYN / "FaceSwap/Celeb-DF-v2",
        FRAME_DIR / "celeb/FaceSwap/Celeb-DF-v2",
        "Celeb-DF-v2__", "CelebDF/Celeb-DF-v2"))
    tasks.append((
        CELEB_ROOT / "Celeb-real",
        FRAME_DIR / "celeb/Celeb-real", "", "CelebDF/Celeb-real"))
    tasks.append((
        CELEB_ROOT / "YouTube-real",
        FRAME_DIR / "celeb/YouTube-real", "", "CelebDF/YouTube-real"))
    for cat, method in TEST_METHODS:
        tasks.append((
            CELEB_SYN / f"{cat}/{method}",
            FRAME_DIR / "celeb" / cat / method,
            f"{method}__", f"{cat}/{method}"))
    return tasks


# ── Worker init (creates MediaPipe detector per process) ──────────────────────

_detector = None

def init_worker(tflite_path_str):
    global _detector
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python.vision import FaceDetector, FaceDetectorOptions
    opts = FaceDetectorOptions(
        base_options=mp_python.BaseOptions(model_asset_path=tflite_path_str),
        min_detection_confidence=0.5)
    _detector = FaceDetector.create_from_options(opts)


def detect_face_crop(frame_bgr):
    """Detect face, expand 1.5x, crop to 299x299. Returns cropped BGR or None."""
    global _detector
    import mediapipe as mp
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = _detector.detect(mp_img)
    if not result.detections:
        return None
    bb = result.detections[0].bounding_box
    cx = bb.origin_x + bb.width / 2
    cy = bb.origin_y + bb.height / 2
    hw = bb.width * FACE_SCALE / 2
    hh = bb.height * FACE_SCALE / 2
    x1 = max(0, int(cx - hw));  x2 = min(w, int(cx + hw))
    y1 = max(0, int(cy - hh));  y2 = min(h, int(cy + hh))
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (CROP_SIZE, CROP_SIZE))


def center_crop(frame_bgr):
    h, w = frame_bgr.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return cv2.resize(frame_bgr[y0:y0+s, x0:x0+s], (CROP_SIZE, CROP_SIZE))


def process_video(args):
    """
    Args: (video_path_str, out_dir_str, prefix)
    Returns: (video_id, n_ok, n_failed, error_msg)
    """
    video_path_str, out_dir_str, prefix = args
    video_path = Path(video_path_str)
    out_dir    = Path(out_dir_str)
    stem       = video_path.stem
    video_id   = prefix + stem

    out_paths = [out_dir / f"{stem}_{i:02d}.jpg" for i in range(N_FRAMES)]

    # Resumable check
    if all(p.exists() for p in out_paths):
        return (video_id, N_FRAMES, 0, None)

    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path_str)
    if not cap.isOpened():
        return (video_id, 0, N_FRAMES, "cannot_open")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 1:
        cap.release()
        return (video_id, 0, N_FRAMES, "no_frames")

    # Uniformly sampled frame indices
    indices = [min(int(total * i / N_FRAMES), total - 1) for i in range(N_FRAMES)]

    n_ok = n_fail = n_face_miss = 0
    for i, idx in enumerate(indices):
        out_path = out_paths[i]
        if out_path.exists():
            n_ok += 1
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            n_fail += 1
            continue
        crop = detect_face_crop(frame)
        if crop is None:
            crop = center_crop(frame)  # fallback
            n_face_miss += 1
        cv2.imwrite(str(out_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        n_ok += 1

    cap.release()

    error_msg = None
    if n_fail > 0:
        error_msg = f"read_failed:{n_fail}"
    elif n_face_miss >= N_FRAMES * 0.8:
        error_msg = f"face_miss:{n_face_miss}"

    return (video_id, n_ok, n_fail, error_msg)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    FRAME_DIR.mkdir(parents=True, exist_ok=True)

    tasks = build_tasks()
    print(f"  Workers: {args.workers}")
    print(f"  Tasks:   {len(tasks)} dataset/method groups")
    print(f"  Output:  {FRAME_DIR}\n")

    # Collect all (video_path, out_dir, prefix) work items
    all_work = []
    task_ranges = []  # (task_desc, start_idx, end_idx)
    for src_dir, out_dir, prefix, desc in tasks:
        if not src_dir.exists():
            print(f"  WARN: missing {src_dir} — skipping {desc}")
            task_ranges.append((desc, len(all_work), len(all_work)))
            continue
        videos = sorted(src_dir.glob("*.mp4"))
        start = len(all_work)
        for v in videos:
            all_work.append((str(v), str(out_dir), prefix))
        task_ranges.append((desc, start, len(all_work)))
        print(f"  {desc:<35} {len(videos):>6} videos")

    total_videos = len(all_work)
    print(f"\n  Total videos: {total_videos}")
    print("  Starting extraction...\n")

    t0 = time.time()
    fail_lines = []

    with Pool(processes=args.workers,
              initializer=init_worker,
              initargs=(str(TFLITE),)) as pool:
        results = []
        completed = 0
        for res in pool.imap_unordered(process_video, all_work, chunksize=4):
            results.append(res)
            completed += 1
            if completed % 500 == 0 or completed == total_videos:
                elapsed = time.time() - t0
                rate = completed / elapsed
                eta = (total_videos - completed) / rate if rate > 0 else 0
                print(f"  [{completed:>6}/{total_videos}] "
                      f"{elapsed/60:.0f}min elapsed, "
                      f"ETA {eta/60:.0f}min", flush=True)

    # Index results by video_id
    result_map = {r[0]: r for r in results}

    # ── Failure log ────────────────────────────────────────────────────────
    for vid_id, n_ok, n_fail, err in results:
        if err and n_ok < N_FRAMES // 2:
            fail_lines.append(f"{vid_id}\t{err}")

    with open(FAIL_LOG, "w") as f:
        f.write("\n".join(fail_lines) + ("\n" if fail_lines else ""))

    # ── Summary table ──────────────────────────────────────────────────────
    print(f"\n{'='*72}")
    print(f"  {'Dataset/Method':<35} | {'Videos':>7} | {'Frames OK':>9} | {'Failed':>6}")
    print(f"  {'─'*68}")

    for desc, start, end in task_ranges:
        if start == end:
            print(f"  {desc:<35} | {'SKIP':>7} |           |")
            continue
        work_chunk = all_work[start:end]
        n_videos   = len(work_chunk)
        n_frames_ok = sum(result_map.get(prefix + Path(vp).stem, (None, 0, 0, None))[1]
                          for vp, _, prefix in work_chunk)
        n_failed    = sum(result_map.get(prefix + Path(vp).stem, (None, 0, 0, None))[2]
                          for vp, _, prefix in work_chunk)
        print(f"  {desc:<35} | {n_videos:>7} | {n_frames_ok:>9} | {n_failed:>6}")

    total_ok   = sum(r[1] for r in results)
    total_fail = sum(r[2] for r in results)
    print(f"  {'─'*68}")
    print(f"  {'TOTAL':<35} | {total_videos:>7} | {total_ok:>9} | {total_fail:>6}")
    print(f"\n  Total time: {(time.time()-t0)/3600:.2f} hr")
    print(f"  Failure log: {FAIL_LOG}  ({len(fail_lines)} entries)")


if __name__ == "__main__":
    main()
