"""
accuracy_validation.py
----------------------
Compare IMU-derived bicep curl flexion angle against a vision-based
ground truth (MediaPipe Pose) extracted from a synchronously recorded
RGB video of the same trial.

Handles the common case where the IMU recording contains a static
calibration / N-pose phase at the start that the video does not have,
which makes the IMU stream lag the video by 10-30+ seconds.

Outputs:
    - Printed summary of MAE / RMSE / bias / SD / Pearson r / 95% LoA
    - timeseries.png   : overlay of IMU and video flexion traces
    - bland_altman.png : Bland-Altman plot of the agreement
    - errors.csv       : per-sample timestamp, video angle, IMU angle, error

Usage:
    # Default: searches +/- 30 s of lag automatically
    python accuracy_validation.py --video trial1.mp4 --csv trial1.csv \
                                  --out results/trial1

    # If the auto-sync still looks off, force a specific lag
    python accuracy_validation.py --video trial1.mp4 --csv trial1.csv \
                                  --out results/trial1 --manual-lag-s -23.0

    # Or trim the calibration phase from the IMU side first
    python accuracy_validation.py --video trial1.mp4 --csv trial1.csv \
                                  --out results/trial1 --imu-trim-start 12.0
"""

from __future__ import annotations
import argparse
import os
import sys
from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import correlate


# =========================================================================
# Quaternion helpers (kept self-contained so this script does not depend
# on main.py). Convention: q = [w, x, y, z], unit length, Hamilton product.
# =========================================================================

def q_normalize(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    n = np.where(n < 1e-12, 1.0, n)
    return q / n


def q_conj(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., 1:] *= -1
    return out


def q_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    out = np.empty_like(a)
    out[..., 0] = aw*bw - ax*bx - ay*by - az*bz
    out[..., 1] = aw*bx + ax*bw + ay*bz - az*by
    out[..., 2] = aw*by - ax*bz + ay*bw + az*bx
    out[..., 3] = aw*bz + ax*by - ay*bx + az*bw
    return out


def enforce_hemisphere(qs: np.ndarray) -> np.ndarray:
    """Flip sign of any quaternion that crosses the double-cover boundary
    so that consecutive samples are continuous."""
    qs = qs.copy()
    for i in range(1, len(qs)):
        if np.dot(qs[i], qs[i - 1]) < 0.0:
            qs[i] = -qs[i]
    return qs


def quat_swing_angle_deg(qm: np.ndarray) -> np.ndarray:
    """Magnitude of the swing component (rotation perpendicular to the
    body Y-axis) of each motion quaternion qm. Returns degrees in [0, 180]."""
    w, x, y, z = qm[..., 0], qm[..., 1], qm[..., 2], qm[..., 3]
    # Twist about Y: project onto Y axis
    norm_wy = np.sqrt(w * w + y * y)
    norm_wy = np.where(norm_wy < 1e-9, 1e-9, norm_wy)
    qt = np.stack([w / norm_wy,
                   np.zeros_like(w),
                   y / norm_wy,
                   np.zeros_like(w)], axis=-1)
    qs = q_mul(qm, q_conj(qt))
    qs = q_normalize(qs)
    sw = qs[..., 0]
    sv = np.linalg.norm(qs[..., 1:], axis=-1)
    return np.degrees(2.0 * np.arctan2(sv, np.abs(sw)))


# =========================================================================
# 1. Video -> elbow flexion angle (ground truth)
# =========================================================================

def extract_video_flexion(video_path: str, side: str = "right") -> np.ndarray:
    """Process the video frame-by-frame and return an (N, 2) array of
    [time_s, flexion_deg]. Flexion is 180 deg minus the inner elbow angle,
    so flexion ~ 0 deg with a fully extended arm and approaches 150+ deg
    at full curl."""
    if not os.path.isfile(video_path):
        raise FileNotFoundError(video_path)

    if side.lower().startswith("r"):
        i_shoulder, i_elbow, i_wrist = 12, 14, 16
    else:
        i_shoulder, i_elbow, i_wrist = 11, 13, 15

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(model_complexity=2,
                        min_detection_confidence=0.6,
                        min_tracking_confidence=0.6,
                        smooth_landmarks=True)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps < 1:
        fps = 30.0
        print(f"[warn] camera FPS unreadable, assuming {fps}", file=sys.stderr)

    out = []
    frame_idx = 0
    print(f"Processing video at {fps:.1f} fps ...")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pose.process(rgb)
        t = frame_idx / fps

        if result.pose_landmarks is not None:
            lm = result.pose_landmarks.landmark
            s = np.array([lm[i_shoulder].x, lm[i_shoulder].y])
            e = np.array([lm[i_elbow].x,    lm[i_elbow].y])
            w = np.array([lm[i_wrist].x,    lm[i_wrist].y])
            v1 = s - e
            v2 = w - e
            n1 = np.linalg.norm(v1)
            n2 = np.linalg.norm(v2)
            if n1 > 1e-6 and n2 > 1e-6:
                cos_a = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
                inner_deg = np.degrees(np.arccos(cos_a))
                flexion_deg = 180.0 - inner_deg
                out.append((t, flexion_deg))
        frame_idx += 1

    cap.release()
    pose.close()

    if len(out) < 30:
        raise RuntimeError(f"Video gave only {len(out)} valid pose frames "
                           f"-- check camera angle and lighting")
    arr = np.array(out, dtype=np.float64)
    print(f"  {len(arr)} valid pose frames over {arr[-1, 0]:.1f} s")
    return arr


# =========================================================================
# 2. CSV -> IMU swing angle
# =========================================================================

def extract_imu_flexion(csv_path: str,
                        n_pose_t0: float = 2.0,
                        n_pose_t1: float = 8.0) -> np.ndarray:
    """Read a recording produced by main.py (columns:
    timestamp_ms, qu_w/x/y/z, ql_w/x/y/z, ...) and return an (N, 2) array
    of [time_s, flexion_deg]. The IMU flexion angle is the magnitude of
    the swing component of q_motion = q_rel(t) - q_rel(N-pose)."""
    df = pd.read_csv(csv_path)
    cols = ["qu_w", "qu_x", "qu_y", "qu_z",
            "ql_w", "ql_x", "ql_y", "ql_z"]
    for c in cols:
        if c not in df.columns:
            raise KeyError(f"column '{c}' missing in {csv_path}")

    t = (df["timestamp_ms"].to_numpy() - df["timestamp_ms"].iloc[0]) / 1000.0
    qu = q_normalize(df[["qu_w", "qu_x", "qu_y", "qu_z"]].to_numpy(float))
    ql = q_normalize(df[["ql_w", "ql_x", "ql_y", "ql_z"]].to_numpy(float))
    qu = enforce_hemisphere(qu)
    ql = enforce_hemisphere(ql)

    # Relative joint orientation: q_rel = q_upper^{-1} * q_wrist
    q_rel = q_mul(q_conj(qu), ql)
    q_rel = enforce_hemisphere(q_rel)

    # N-pose reference: average q_rel inside [n_pose_t0, n_pose_t1]
    mask = (t >= n_pose_t0) & (t <= n_pose_t1)
    if mask.sum() < 5:
        print(f"[warn] N-pose window {n_pose_t0}-{n_pose_t1}s has only "
              f"{mask.sum()} samples; using first 1.0 s instead",
              file=sys.stderr)
        mask = t <= max(t[5], 1.0)
    q_ref = q_normalize(q_rel[mask].mean(axis=0))
    print(f"  N-pose ref quaternion: {q_ref.round(3)}")

    # q_motion = q_ref^{-1} * q_rel(t)  (motion away from N-pose)
    q_ref_inv = q_conj(q_ref)
    q_motion = q_mul(np.broadcast_to(q_ref_inv, q_rel.shape), q_rel)
    q_motion = enforce_hemisphere(q_motion)

    flex = quat_swing_angle_deg(q_motion)
    return np.column_stack([t, flex])


# =========================================================================
# 3. Synchronisation via cross-correlation
# =========================================================================

@dataclass
class Aligned:
    t: np.ndarray
    a_video: np.ndarray
    a_imu: np.ndarray
    lag_s: float


def synchronise(video: np.ndarray,
                imu: np.ndarray,
                fs: float = 30.0,
                max_lag_s: float = 30.0,
                manual_lag_s: Optional[float] = None) -> Aligned:
    """Resample both signals to a common rate `fs`, find the lag that
    maximises their cross-correlation (or use `manual_lag_s` if given),
    and return the aligned traces over the post-shift overlap region.

    Convention: the IMU time axis is replaced by ``t_imu + lag_s``.
        * ``lag_s > 0``  -> IMU is moved LATER  (useful when IMU was early)
        * ``lag_s < 0``  -> IMU is moved EARLIER (useful when IMU has a
                            calibration phase the video does not have)
    """
    fs_inv = 1.0 / fs

    # ------------------------------------------------------------------
    # Step 1: determine the lag
    # ------------------------------------------------------------------
    if manual_lag_s is not None:
        lag_s = float(manual_lag_s)
        print(f"  using manual lag (IMU relative to video): {lag_s:+.3f} s")
    else:
        # Cross-correlate on the natural (pre-shift) overlap. Both signals
        # are zero-meaned so the long static portion in the IMU calibration
        # phase does not bias the result.
        t0 = max(video[0, 0], imu[0, 0])
        t1 = min(video[-1, 0], imu[-1, 0])
        if t1 - t0 < 5.0:
            raise RuntimeError("video and IMU recordings barely overlap")

        t_xc = np.arange(t0, t1, fs_inv)
        a_v_xc = np.interp(t_xc, video[:, 0], video[:, 1])
        a_i_xc = np.interp(t_xc, imu[:, 0], imu[:, 1])

        v_z = a_v_xc - a_v_xc.mean()
        i_z = a_i_xc - a_i_xc.mean()

        corr = correlate(v_z, i_z, mode="full")
        lags = np.arange(-len(t_xc) + 1, len(t_xc))

        # Cap the requested search range to what the data can support.
        max_lag_samples = min(int(max_lag_s * fs), len(t_xc) - 1)
        if max_lag_samples < 1:
            raise RuntimeError("max_lag_s smaller than one sample")
        keep = np.abs(lags) <= max_lag_samples
        best = lags[keep][np.argmax(corr[keep])]
        lag_s = best / fs

        eff_max = max_lag_samples / fs
        print(f"  best lag (IMU relative to video): {lag_s:+.3f} s "
              f"(searched +/- {eff_max:.1f} s)")
        if abs(lag_s) >= 0.95 * eff_max:
            print("  [warn] best lag is at the search boundary -- the true "
                  "lag is probably larger. Re-run with a bigger --max-lag-s "
                  "or pass --manual-lag-s.", file=sys.stderr)

    # ------------------------------------------------------------------
    # Step 2: apply the lag and recompute the overlap region
    # IMPORTANT: the original code reused the pre-shift t_common here, which
    # caused np.interp to clamp out-of-range samples to the boundary value
    # and silently corrupt the metrics. We recompute the overlap from the
    # shifted IMU time axis.
    # ------------------------------------------------------------------
    imu_t_shifted = imu[:, 0] + lag_s
    t0 = max(video[0, 0], imu_t_shifted[0])
    t1 = min(video[-1, 0], imu_t_shifted[-1])

    if t1 - t0 < 5.0:
        raise RuntimeError(
            f"After alignment (lag = {lag_s:+.2f} s), the post-shift "
            f"overlap is only {t1 - t0:.1f} s. Check the recordings or "
            f"the lag value.")

    t_common = np.arange(t0, t1, fs_inv)
    a_v = np.interp(t_common, video[:, 0],   video[:, 1])
    a_i = np.interp(t_common, imu_t_shifted, imu[:, 1])

    print(f"  post-shift overlap: {t0:.2f} s .. {t1:.2f} s "
          f"({len(t_common)} samples, {t1 - t0:.1f} s)")

    return Aligned(t=t_common, a_video=a_v, a_imu=a_i, lag_s=lag_s)


# =========================================================================
# 4. Metrics
# =========================================================================

def compute_metrics(a_video: np.ndarray, a_imu: np.ndarray) -> dict:
    err = a_imu - a_video
    bias = float(np.mean(err))
    sd = float(np.std(err, ddof=1))
    return {
        "n_samples":    int(len(err)),
        "MAE_deg":      float(np.mean(np.abs(err))),
        "RMSE_deg":     float(np.sqrt(np.mean(err ** 2))),
        "Bias_deg":     bias,
        "SD_err_deg":   sd,
        "Pearson_r":    float(np.corrcoef(a_video, a_imu)[0, 1]),
        "LoA_lower":    bias - 1.96 * sd,
        "LoA_upper":    bias + 1.96 * sd,
        "MaxAbsErr_deg": float(np.max(np.abs(err))),
        "video_range":  (float(a_video.min()), float(a_video.max())),
        "imu_range":    (float(a_imu.min()), float(a_imu.max())),
    }


def print_metrics(m: dict, lag_s: float) -> None:
    print()
    print("=" * 60)
    print("  Bicep flexion accuracy: IMU vs MediaPipe ground truth")
    print("=" * 60)
    print(f"  Samples compared       : {m['n_samples']}")
    print(f"  Sync lag applied       : {lag_s:+.3f} s")
    print(f"  Video angle range      : {m['video_range'][0]:.1f}\u00b0 "
          f"..  {m['video_range'][1]:.1f}\u00b0")
    print(f"  IMU   angle range      : {m['imu_range'][0]:.1f}\u00b0 "
          f"..  {m['imu_range'][1]:.1f}\u00b0")
    print("-" * 60)
    print(f"  MAE                    : {m['MAE_deg']:5.2f}\u00b0")
    print(f"  RMSE                   : {m['RMSE_deg']:5.2f}\u00b0")
    print(f"  Bias                   : {m['Bias_deg']:+.2f}\u00b0")
    print(f"  SD of error            : {m['SD_err_deg']:5.2f}\u00b0")
    print(f"  Pearson r              : {m['Pearson_r']:.4f}")
    print(f"  95% LoA                : [{m['LoA_lower']:+.2f}\u00b0, "
          f"{m['LoA_upper']:+.2f}\u00b0]")
    print(f"  Max absolute error     : {m['MaxAbsErr_deg']:.2f}\u00b0")
    print("=" * 60)


# =========================================================================
# 5. Plots
# =========================================================================

def make_plots(al: Aligned, m: dict, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(al.t, al.a_video, color="black", lw=1.4,
            label="MediaPipe (ground truth)")
    ax.plot(al.t, al.a_imu, color="C3", lw=1.2, alpha=0.85,
            label="IMU (relative quaternion)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Elbow flexion angle (\u00b0)")
    ax.set_title(f"Bicep flexion: IMU vs Vision   "
                 f"(lag = {al.lag_s:+.2f} s, "
                 f"MAE = {m['MAE_deg']:.2f}\u00b0, "
                 f"r = {m['Pearson_r']:.3f})")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "timeseries.png"), dpi=150)
    plt.close(fig)

    mean = 0.5 * (al.a_video + al.a_imu)
    diff = al.a_imu - al.a_video
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(mean, diff, s=8, alpha=0.4, color="C0")
    ax.axhline(m["Bias_deg"], color="r", lw=1.5,
               label=f"Bias = {m['Bias_deg']:+.2f}\u00b0")
    ax.axhline(m["LoA_upper"], color="r", lw=1.0, ls="--",
               label=f"+1.96\u00b7SD = {m['LoA_upper']:+.2f}\u00b0")
    ax.axhline(m["LoA_lower"], color="r", lw=1.0, ls="--",
               label=f"-1.96\u00b7SD = {m['LoA_lower']:+.2f}\u00b0")
    ax.set_xlabel("Mean of IMU and video angle (\u00b0)")
    ax.set_ylabel("IMU - video angle (\u00b0)")
    ax.set_title("Bland\u2013Altman: IMU vs Vision")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "bland_altman.png"), dpi=150)
    plt.close(fig)

    pd.DataFrame({"t_s": al.t,
                  "video_deg": al.a_video,
                  "imu_deg": al.a_imu,
                  "err_deg": al.a_imu - al.a_video}
                 ).to_csv(os.path.join(out_dir, "errors.csv"), index=False)


# =========================================================================
# 6. CLI
# =========================================================================

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True, help="path to mp4 / mov / avi")
    p.add_argument("--csv",   required=True, help="path to IMU CSV from main.py")
    p.add_argument("--out",   default="accuracy_results", help="output dir")
    p.add_argument("--side",  default="right", choices=["left", "right"])
    p.add_argument("--npose-start", type=float, default=2.0)
    p.add_argument("--npose-end",   type=float, default=8.0)
    p.add_argument("--fs",    type=float, default=30.0,
                   help="common resampling rate (Hz)")
    p.add_argument("--max-lag-s", type=float, default=30.0,
                   help="cross-correlation lag search range in seconds "
                        "(default: 30.0). Increase if your IMU has a "
                        "calibration phase longer than this.")
    p.add_argument("--manual-lag-s", type=float, default=None,
                   help="bypass cross-correlation and apply this lag "
                        "(IMU time axis is shifted by this many seconds; "
                        "negative shifts the IMU earlier in time).")
    p.add_argument("--imu-trim-start", type=float, default=0.0,
                   help="discard the first N seconds of the IMU recording "
                        "BEFORE alignment (e.g. to drop a static "
                        "calibration phase). Time is rebased to 0 after "
                        "trimming. The N-pose reference is still computed "
                        "on the original (untrimmed) data.")
    args = p.parse_args()

    print("[1/4] Extracting MediaPipe ground truth ...")
    video = extract_video_flexion(args.video, side=args.side)

    print("[2/4] Extracting IMU swing angle ...")
    imu = extract_imu_flexion(args.csv,
                              n_pose_t0=args.npose_start,
                              n_pose_t1=args.npose_end)

    if args.imu_trim_start > 0.0:
        n_before = len(imu)
        imu = imu[imu[:, 0] >= args.imu_trim_start]
        if len(imu) < 30:
            raise RuntimeError(
                f"After --imu-trim-start={args.imu_trim_start}s only "
                f"{len(imu)} IMU samples remain.")
        # Rebase time to 0 so any further lag found by cross-correlation
        # reflects only residual mis-alignment after the trim.
        imu[:, 0] = imu[:, 0] - imu[0, 0]
        print(f"  trimmed first {args.imu_trim_start:.1f} s of IMU "
              f"({n_before - len(imu)} samples removed); rebased to t = 0")

    print("[3/4] Synchronising streams ...")
    aligned = synchronise(video, imu,
                          fs=args.fs,
                          max_lag_s=args.max_lag_s,
                          manual_lag_s=args.manual_lag_s)

    print("[4/4] Computing metrics and plots ...")
    metrics = compute_metrics(aligned.a_video, aligned.a_imu)
    print_metrics(metrics, aligned.lag_s)
    make_plots(aligned, metrics, args.out)
    print(f"\n  Wrote: {args.out}/timeseries.png")
    print(f"  Wrote: {args.out}/bland_altman.png")
    print(f"  Wrote: {args.out}/errors.csv")


if __name__ == "__main__":
    main()