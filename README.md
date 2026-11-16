# Pulse or Provenance? What rPPG-Based Deepfake Detectors Learn

Code and evaluation splits for the FG 2027 paper "Pulse or Provenance? What rPPG-Based Deepfake Detectors Learn" (Othmane Harraq, Tamer Aldwairi).

Remote photoplethysmography (rPPG) detectors are motivated by the idea that synthesized faces have no cardiac signal. We test what such detectors actually use on Celeb-DF++ (22 forgery methods) and FaceForensics++ (FF++), with one identically sampled window (the first 160 frames) per real and fake video. On talking-face forgeries a plain CHROM trace reaches 0.998 AUC, above a dedicated rPPG extractor (RhythmFormer, 0.869). The signal is as strong from background regions and from full frames without face detection, lies above the 0.7 to 4 Hz heart-rate band (mostly near the 12.5 Hz Nyquist limit at 25 fps), disappears when frames are shuffled, and survives normalization of frame rate, resolution and encoding. Removing it makes fakes look real, adding it makes reals look fake, and injecting a synthetic pulse has little effect. Controlled self-reenactments with LivePortrait and TPSMM show that animating a face from a single frame introduces the signal. Detectors trained on Celeb-DF++ label over 99% of real FF++ videos as fake, so they largely encode video source, and a frozen CLIP detector behaves the same way. We also show that the official Celeb-DF and Celeb-DF++ splits share identities and source content between training and test, and that protocols reusing test videos inflate weak detectors by up to 0.30 AUC.

This repository contains code and split lists only. It contains no videos, frames, crops, traces, features, model weights or result files derived from Celeb-DF, Celeb-DF++ or FaceForensics++, whose licenses do not allow redistribution.

## Repository layout

```
configs/
  paths.example.json     template for the single machine-specific config file (copy to configs/paths.json)
  v_jobs.txt             the 70 training jobs behind the V cells (Table I green background/full frame, Table II res_norm bands)
scripts/
  install_splits.py      writes the split and sample lists to where the code reads them
  run_stage.py           runs one pipeline stage (dry run first, then the real run)
  run_v_jobs.py          runs configs/v_jobs.txt, then the V bootstrap and the P3 background bands
splits/                  split and sample lists (file names only), see "Splits"
src/
  rppg_paths.py          reads configs/paths.json; every data, results and external-repository path comes from here
  extract_frames.py, extract_waveforms_*.py
                         frame sampling and the stored RhythmFormer waveforms (one 160-frame window per video)
  run_*.py               earlier CLIP / rPPG+DCT scripts; fglib.py copies their model and training code and records
                         their checksums in every run's provenance file, so they are kept unchanged
  fg2027/                the experiment pipeline (stages R, S, T, U and the V/W scripts)
```

Main modules in `src/fg2027/`:

| Module | Purpose |
|---|---|
| `fglib.py` | shared constants (seeds, identity split, method list), CLIP/rPPG/DCT heads (`ConcatLip`, `FusionBSub`, `CLIPOnlyMLP`), training loops, run files |
| `c_lib.py` | video decoding, BlazeFace box, background region, CHROM, RhythmFormer wrapper, frame-shuffle permutation |
| `c_train.py` | 1D ResNet, per-window z-score, frequency bands (`band`: <0.7, 0.7-4, 4-12 Hz) and notches |
| `night_lib.py` | 1D ResNet trainer (`train_resnet`, fixed 30 epochs), prediction, EER threshold, low-pass and band-noise interventions |
| `r_extract.py`, `r_lib.py`, `r_train.py` | matched sampling: per-frame face/background/full-frame RGB means, traces (CHROM, POS, green, RhythmFormer), conditions (plain, shuffled, bands), the matched video set (>= 160 frames) |
| `r_eval.py`, `c_stats.py`, `t5_n1.py`, `r5.py` | metrics, 1,000-resample video bootstrap, identity-cluster bootstrap |
| `run_one.py`, `n_runone.py`, `t_root.py`, `t1_extract.py`, `t1_cache.py` | CLIP / Xception / rPPG+DCT / fusion protocols (E1 GF-eval, E2 LOMO and random split, S0/N3 identity-disjoint) on the matched window-0 feature cache |
| `t2.py`, `w.py`, `w2.py`, `u1.py`, `u8.py` | interventions: low-pass, band removal, band noise, synthetic pulse injection |
| `s2.py`, `s3.py`, `s4_j3.py`, `r8.py` | cross-source scoring, real vs real, cross-dataset transfer, FF++ window-position diagnostic |
| `q1_*.py`, `t6.py`, `t6_tps_generate.py` | controlled self-reenactment with LivePortrait and TPSMM |
| `l0.py`, `l1.py`, `l2.py`, `n_l2.py`, `o2.py`, `o3.py`, `t5_o3.py`, `u10.py` | split overlap analysis and overlap-removal experiments |
| `u9.py`, `r10.py` | standard frame detectors on the strict protocol; DeepFakesON-Phys baseline |
| `t_figs.py`, `u7.py` | figures and spectra |
| `rev_stages.py`, `s_stages.py`, `t_stages.py`, `u_stages.py`, `night_stages.py`, `pipeline.py` | stage definitions and the job runner (at most 4 parallel processes, failed jobs retried once) |

## Setup

Requirements: Linux, Python 3.10, an NVIDIA GPU with CUDA 11.8 drivers, ffmpeg-capable OpenCV (installed by the requirements).

```
python3.10 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pip install --force-reinstall --no-deps opencv-python-headless==4.13.0.92   # headless cv2, as in our environment (no libGL needed)
cp configs/paths.example.json configs/paths.json      # then edit the paths
python src/rppg_paths.py                              # prints the resolved paths
```

External components (not redistributed here):

- RhythmFormer: clone the official RhythmFormer repository, install its requirements, and place the UBFC cross-dataset checkpoint at `<rhythmformer_repo>/PreTrainedModels/UBFC_cross_RhythmFormer.pth`. Set `rhythmformer_repo`.
- MediaPipe BlazeFace short-range model: download `blaze_face_short_range.tflite` from the MediaPipe face detector model page into `<data_root>/`.
- LivePortrait (self-reenactment, Section V): clone the official repository with its pretrained weights into its own environment and set `liveportrait_repo`. The two `q1_lp_*.py` scripts run in that environment.
- TPSMM (self-reenactment, Section V): `src/fg2027/t6_setup.sh` creates its environment at `tpsmm_python`, clones the official repository into `tpsmm_repo` and fetches the VoxCeleb checkpoint. `u5_ckpt.py` tries the alternative checkpoint sources listed in the TPSMM README.
- DeepFakesON-Phys (optional baseline, R10): see "Optional: DeepFakesON-Phys baseline" below.
- CLIP ViT-L/14 and Xception weights are downloaded by the `clip` and `timm` packages on first use.

MediaPipe needs `libEGL.so.1` and `libGLESv2.so.2`. If your system does not have them, build the stub libraries and put them on the library path:

```
cd src/fg2027/glstub
gcc -shared -fPIC -o libEGL.so.1 egl_stub.c
gcc -shared -fPIC -o libGLESv2.so.2 gles_stub.c
export LD_LIBRARY_PATH=$PWD:$LD_LIBRARY_PATH
```

Hardware: all results were produced on one NVIDIA L4 (24 GB) with at most 4 parallel processes. Runs are deterministic (`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.use_deterministic_algorithms`, fixed seeds 42, 7, 123, 999, 2024; 10 seeds for GF-eval).

## Datasets

Obtain the datasets from their official sources under their own terms. We do not provide copies.

- Celeb-DF++ (Li et al., 2025, arXiv:2507.18015): https://github.com/OUC-VAS/Celeb-DF-PP (includes the Celeb-DF-v2 forgeries, the Celeb-DF real videos and the official test list)
- Celeb-DF (v2) (Li et al., CVPR 2020): https://github.com/yuezunli/celeb-deepfakeforensics
- FaceForensics++ c23 (Rossler et al., ICCV 2019): https://github.com/ondyari/FaceForensics

Expected layout under `data_root` (the code calls the Celeb-DF++ folder `Celeb-DF-v3`):

```
<data_root>/
  Celeb-DF-v3/
    Celeb-real/*.mp4
    YouTube-real/*.mp4
    Celeb-synthesis/FaceSwap/<Method>/*.mp4        BlendFace, Celeb-DF-v2, GHOST, HifiFace, InSwapper, MobileFaceSwap, SimSwap, UniFace
    Celeb-synthesis/FaceReenact/<Method>/*.mp4     DaGAN, FSRT, HyperReenact, LIA, LivePortrait, MCNET, TPSMM
    Celeb-synthesis/TalkingFace/<Method>/*.mp4     AniTalker, EchoMimic, EDTalk, FLOAT, IP_LAP, Real3DPortrait, SadTalker
    List_of_testing_videos.txt
  FaceForensics++/
    original_sequences/youtube/c23/videos/*.mp4
    manipulated_sequences/<Method>/c23/videos/*.mp4   Deepfakes, Face2Face, FaceSwap, FaceShifter, NeuralTextures
  blaze_face_short_range.tflite
```

Generated data (RhythmFormer waveforms in `waveforms/`, transcoded variants in `normalized_tf/`) is written under `data_root`; all results go to `results_root` (default `<data_root>/results/fg2027`).

## Splits

All files in `splits/` list file names relative to the dataset roots; none contains media or features.

| File | Content |
|---|---|
| `celebdfpp_identity_partition.csv` | the 59 Celeb-DF++ identities: 41 train, 9 validation (id8, id12, id19, id22, id34, id42, id44, id52, id56), 9 test (id0, id4, id6, id11, id13, id16, id23, id27, id54) |
| `celebdfpp_strict_identity_split.csv` | every Celeb-DF++ video with `file, video_id, method, category, label, identities, split, exclusion_reason`. Face-swap and face-reenactment file names name two identities; such a fake is kept only if both identities are in the same split, otherwise `split = excluded` (13,358 videos). Talking-face fakes name one celebrity. YouTube-real videos have no identity and are training data |
| `ff_official_split.csv`, `ff_official_pairs.csv` | FaceForensics++ c23: the official split (pairs from the FaceForensics++ repository); a real video belongs to the split of its pair, a fake A_B to the split of pair (A, B). FF++ has no identity labels, so the paper uses this official split, not a 41/9/9 split. `in_g2_sample` marks the 1,000 reals and 300 fakes per method used |
| `samples/c2b_tf_sample.csv` | talking-face sample: all Celeb-real videos and 600 fakes per method |
| `samples/f2_fsfr_sample.csv` | face-swap / face-reenactment sample from the strict split (all strict-test fakes, the rest drawn from train/val) |
| `samples/g2_ff_sample.csv` | FF++ sample, official split |
| `samples/q1_selfreenact_sample.csv` | the 200 Celeb-real clips used for self-reenactment |
| `celebdfpp_official/l1_items.csv` | the official Celeb-DF++ train/test lists with the overlap flags behind Table VII |
| `matched_sampling_membership.csv` | for each extraction set, every sampled video, whether it is in the matched set, and why not |
| `exclusions.csv` | the excluded rows of the previous file: fewer than 160 native frames, face not detected, decode failures |

Matched sampling: every video contributes its first 160 frames; videos with fewer than 160 frames are excluded, never resampled. This removes all HyperReenact videos and 43% of talking-face fakes (fps25 variant), 9% of face-swap / face-reenactment fakes, and almost no real videos. Test-set sizes (fakes / reals): TF fps25 384 / 98, FS 568 / 99, FR 315 / 99, FF++ 207 / 139, TF res_norm 637 / 99.

Write the lists to the locations the code reads (paths become absolute under your `data_root`; existing files are kept unless `--force`):

```
python scripts/install_splits.py --check
```

## Reproducing the paper

Run the commands from `src/fg2027` unless stated otherwise. `python ../../scripts/run_stage.py STAGE` runs a stage as a dry run (one seed, `_dry` outputs) and then for real; `--real-only` skips the dry run. Stages skip jobs whose outputs exist, so they can be restarted. Job logs are in `<results_root>/logs/jobs`, and `progress.log`, `failures.log` and `decisions.md` in `<results_root>`. Scripts with sharded work take `--shard i --nshards n`; run i = 0..n-1 (we used 4).

### 1. Data preparation

```
python ../../scripts/install_splits.py
python ../extract_waveforms_celebdf.py              # RhythmFormer waveforms (Celeb-DF++)  -> <data_root>/waveforms/CelebDF
python ../extract_waveforms_fsfr.py                 #                       (FS / FR)       -> <data_root>/waveforms/{FaceSwap,FaceReenact}
python ../extract_waveforms_ff.py                   #                       (FF++)          -> <data_root>/waveforms/FaceForensics++
python c_sample.py --transcode fps25 --shard i --nshards 4      # 25 fps by frame dropping, identical re-encode for both classes
python d_transcode.py res_norm --shard i --nshards 4            # face crop 256x256, 30 fps (Table II)
python d_transcode.py res25 --shard i --nshards 4               # crop, resolution, fps and codec normalized (Table II)
python d_transcode.py fps25_crf35 --shard i --nshards 4         # heavier compression (Section IV.D)
python d_transcode.py fps25_crf40 --shard i --nshards 4
python c_extract.py --set S --shard i --nshards 4               # S in native, fps25, res25, fps25_crf35, fps25_crf40, f_native, g_native
python p3_standalone.py extract --csv <results_root>/C/c2b_sample.csv --model <data_root>/blaze_face_short_range.tflite \
       --out <results_root>/P/p3_extract --shard i --nshards 4  # independent reimplementation (Table II)
```

Self-reenactment inputs (LivePortrait, run the two `q1_lp_*` scripts in the LivePortrait environment):

```
python q1_prepare.py                                             # driving clips and first frames -> Q/inputs
python q1_lp_generate.py --mode M --sample <results_root>/Q/q1_sample.csv --inputs <results_root>/Q/inputs --out <results_root>/Q/gen   # M in a, a2, b
python q1_lp_realcrop.py --sample <results_root>/Q/q1_sample.csv --inputs <results_root>/Q/inputs --out <results_root>/Q/gen
python q1_common.py encode --shard i --nshards 4                 # common re-encode of every version
python q1_common.py meta
```

### 2. Matched sampling, regions, signals, bands, shuffle (Table I, Table IV, Figs. 1 and 2)

```
python ../../scripts/run_stage.py R1          # extraction of all sets + 1D ResNets: face/background/full-frame CHROM, green, RhythmFormer
python ../../scripts/run_stage.py R2          # POS traces (+ POS cross-source scoring)
python ../../scripts/run_stage.py U7          # averaged spectra and 4-12 Hz power share (Fig. 2)
python r3.py metrics                          # PR-AUC, EER, balanced AUC (Section III.E)
python ../../scripts/run_stage.py R5          # identity-level bootstrap intervals
python ../../scripts/run_stage.py R6          # window lengths 80 / 128 / 160 and validation selection
python ../../scripts/run_stage.py R7          # extraction failures and exclusions
```

Outputs: `R/r1_bootstrap.csv` (Table I CHROM, green, RhythmFormer rows and every Table IV entry), `R/r2_bootstrap.csv` (Table I POS rows), `U/u7_high_band.csv` and `U/u7_spectra.csv` (Fig. 2), `R/r3_metrics.csv`, `R/r5_cluster_bootstrap.csv`, `R/r6_summary.csv`, `R/r6_selection.csv`, `R/r7_summary.csv`. Expected: TF face CHROM 0.998 [0.997, 1.000], RhythmFormer 0.869, shuffled 0.521, 4-12 Hz 0.992, 0.7-4 Hz 0.943.

### 3. Normalization ladder and file-format controls (Table II, Section IV.D)

```
python ../../scripts/run_stage.py T3          # res_norm and res25 models, bands; the standalone reimplementation (P3)
python ../../scripts/run_stage.py U6          # static colour statistics, keyframe notch vs control notch, CRF 35 / 40
```

Outputs: `T/t3_bootstrap.csv`, `T/t3_p3_results.csv`, `U/u6_bootstrap.csv`, `U/u6_c3_scalars_fps25.csv`. Expected: res25 0.986, reimplementation 0.989 (face) and 0.995 (background), notch 0.995 vs 0.999, CRF 40 0.857 without and 0.931 with retraining.

### 4. Interventions (Table III, Section IV.E)

```
python t2.py models --signal G                # unmodified TF fps25 models, 5 seeds; G in green, chrom, bg_green, bg_chrom, rppg (j1a uses all five)
python t2.py j1a                              # low-pass 4/6/8 Hz on fakes, 4-12 Hz noise on reals
python w.py lp                                # low-pass explained: scores, band shares, smoothness
python w.py band                              # band removal from fake traces (4-12, 0.7-4 Hz and controls)
python w.py nyq                               # removal up to the 12.5 Hz Nyquist limit
python w2.py real                             # baseline flips; 12-12.5 Hz and 4-12.5 Hz noise on reals
python w2.py self                             # near-Nyquist power share in the self-reenactments
python ../../scripts/run_stage.py U1          # 0.7-4 Hz removal from reals vs equal-width control bands
python ../../scripts/run_stage.py U8          # synthetic pulse injection into fakes (x0.5, x1, x2)
```

Outputs: `T/t2_j1a_results.csv`, `W/w1_lowpass_explained.csv`, `W/w3_fake_band_removal.csv`, `W/w3b_nyquist_check.csv`, `W/w4_real_noise.csv`, `W/w5_self_highband.csv`, `W/w5_tf_fps25_highband.csv`, `U/u1_results.csv`, `U/u8_results.csv`. Expected: fakes low-passed at 8 Hz AUC 0.589; fakes with 12-12.5 Hz removed AUC 0.825; reals with fake-level 12-12.5 Hz noise AUC 0.510. In `U/u1_results.csv` and `U/u8_results.csv`, `reals_flipped` and `fakes_flipped_to_real` count videos that changed side relative to the unmodified trace; `fake_as_real` is the total on the wrong side of the threshold, the definition used by the W files.

### 5. Where the signal comes from (Section V, Fig. 3, Table IV)

```
bash t6_setup.sh                              # TPSMM environment, repository and checkpoint
python ../../scripts/run_stage.py U5          # checkpoint check, then T6: TPSMM generation, paste-back, re-encode, window-0 extraction,
                                              # real vs own reenactment models, band power, detectors on every version
python ../../scripts/run_stage.py R8          # FF++ models with all real windows, and the window-position diagnostic (FF++ 0.901)
```

Outputs: `T/t6_bootstrap.csv` (LivePortrait a 0.830, b 0.931, a2 0.582; TPSMM a 0.767, b 0.896), `T/t6_band_power.csv`, `R/r8_ff_window_effects.csv`.

### 6. Video source (Section VI.A and VI.B, Table V, Fig. 4)

```
python ../../scripts/run_stage.py S2          # window-0 CLIP; detectors trained on TF or all 22 methods score Celeb, YouTube and FF++ reals
python ../../scripts/run_stage.py S3          # real vs real classifiers and the 20-draw random-label control
python ../../scripts/run_stage.py S4          # cross-dataset transfer under matched sampling (Section VIII)
```

Outputs: `S/s2_summary.csv` (Table V), `S/s3_bootstrap.csv`, `S/s3_label_permutations.csv`, `S/s4_bootstrap.csv`.

### 7. General-purpose detectors and fusion (Section VI.C, Table VI)

```
python ../../scripts/run_stage.py T1          # window-0 CLIP / Xception / lip DCT store and the matched feature cache (Celeb-DF++)
python ../../scripts/run_stage.py U4          # the same for FF++, then E1 (GF-eval, cross-dataset) and S0 on the matched cache
python ../../scripts/run_stage.py U9          # face CHROM, CLIP, Xception, RhythmFormer on the strict protocol (Table VI top)
```

Outputs: `U/u9_results.csv`.

### Optional: DeepFakesON-Phys baseline (R10, Section VI.C)

This step is not needed for any table. It scores the published DeepFakesON-Phys model on the talking-face test identities, with its own Haar-cascade face crops and with our BlazeFace crops. Extra requirements:

- the DeepFakesON-Phys repository and its pretrained model, with `deepfakeson_phys_repo` set in the config (the code reads `haarcascade_frontalface_default.xml` from it);
- the baseline scores of the original DeepFakesON-Phys pipeline in `<data_root>/results/deepfakeson_phys_baseline.json` (used by `r10.py report` for comparison);
- the talking-face test videos under `<data_root>/videos/real/*.mp4` and `<data_root>/videos/fake/<Method>/*.mp4`.

```
python ../../scripts/run_stage.py R10         # -> R/r10_results.csv (expected: 0.575 with Haar crops, 0.548 with BlazeFace crops)
```

### 7b. V cells

`configs/v_jobs.txt` holds 70 jobs: green background and full-frame traces (Table I), res_norm bands (Table II) and the rPPG+DCT GF-eval runs on the matched cache (Table VI bottom). Run it after T1, U4 and T3 and the P3 extraction:

```
python ../../scripts/run_v_jobs.py            # then v_runs.py boot and v_runs.py p3bg
```

Outputs: `V/v_runs_bootstrap.csv` (Table I green background and full frame, Table II res_norm bands), `V/v2b_p3_background_bands.csv` (Table II reimplementation, background bands).

### 8. Evaluation pitfalls (Section VII, Tables VII and VIII)

```
python l0.py                                  # overlap in the Celeb-DF-v2 and FF++ official splits
python l1.py                                  # overlap in the Celeb-DF++ official split (Table VII)
python ../../scripts/run_stage.py U2          # T5: random split, LOMO loose / clean / strict, identity-disjoint with fixed epochs,
                                              # overlap removal on the official split (L2, N2, O1), N1 bootstrap, O2 similarity, O3 fine-tuned Xception
python ../../scripts/run_stage.py U10         # paired bootstrap for overlap removal vs random removal
python v4b_boot.py one gfeval                 # Table VI bottom, GF-eval rows (needs step 7b and T5's N1 bootstrap)
python v4b_boot.py one gfeval_clean
python v4b_boot.py table
```

Outputs: `L/l0_*_summary.csv`, `L/l1_summary.csv` (Table VII), `T/root/O/o2_summary.csv`, `T/t5_n1_bootstrap.csv` (Table VIII and Table VI bottom), `T/t5_o1_bootstrap.csv`, `T/t5_o3_bootstrap.csv`, `U/u10_o1_paired.csv`, `V/v4_gfeval_table6.csv`. Expected: LOMO loose rPPG+DCT 0.929, LOMO strict 0.634, CLIP 0.994 and 0.947.

### 9. Figures

```
python t_figs.py                              # -> <results_root>/figures_matched/
```

## Notes

- Every run writes a JSON next to its predictions with the run specification, test counts and the MD5 of every script, so results can be traced to the code that produced them.
- Bootstrap intervals resample test videos 1,000 times within method and class, with reals shared across methods (`r_eval.video_boot`, `c_stats`); identity-level intervals resample test identities (`r5.py`).
- `pipeline.upload` copies results to a Google Cloud Storage bucket only if `bucket` is set in the config.
- Stage code contains a few steps that the paper does not use and that need inputs outside this release: stage R3's re-creation of earlier GF-eval/LOMO runs (needs the pre-matched feature cache), stage T2's CLIP and J1b steps, and the older stages defined in `night_stages.py` and `pipeline.py`. Use the commands above for the paper's results.

- The code in this release differs from the original research code only in path and configuration handling.
- Parts of the code were developed with the assistance of an AI coding tool and reviewed by the authors.

## License

The code is released under the MIT License (see `LICENSE`). The license covers the code only. The datasets (Celeb-DF, Celeb-DF++, FaceForensics++) remain under their own terms, and the split lists in `splits/` only name files from them.

## Citation

```
@misc{harraq2026pulse,
  title  = {Pulse or Provenance? What rPPG-Based Deepfake Detectors Learn},
  author = {Harraq, Othmane and Aldwairi, Tamer},
  year   = {2026},
  note   = {arXiv preprint, ID to be added}
}
```
