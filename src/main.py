"""
main.py — Dual-IMU BLE recorder + real-time exercise performance scorer
            + orientation-invariant pronation/supination detector.

Quick usage:
    python main.py                                    # bicep curl, live BLE
    python main.py --exercise pronation_supination    # twist scoring, live BLE
    python main.py --mode detect                      # detect twists ('yes'/'no')
    python main.py --file run.csv --exercise pronation_supination   # offline replay

The kinematic math is documented inline at each function.
"""

import argparse
import asyncio
import csv
import json
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Optional imports — graceful fallback so a missing library never crashes the demo
# ---------------------------------------------------------------------------
try:
    from pynput import keyboard
    _HAS_KEYBOARD = True
except ImportError:
    print("WARNING: 'pynput' not found. Live keyboard controls disabled. "
          "Run `pip install pynput`.")
    _HAS_KEYBOARD = False

try:
    from ble_receiver import BLEReceiver
    _HAS_BLE = True
except ImportError:
    BLEReceiver = None
    _HAS_BLE = False


# ---------------------------------------------------------------------------
# Keyboard listener (single shared key buffer, GIL-protected)
# ---------------------------------------------------------------------------
shared_key: Optional[str] = None

def on_press(key):
    global shared_key
    try:
        shared_key = key.char.lower()
    except AttributeError:
        pass


# ===========================================================================
#                                 KINEMATICS
# ===========================================================================
@dataclass
class Quaternion:
    """Hamilton quaternion. Convention: q rotates a vector from BODY → WORLD
    via   v_world = q * v_body * q^-1   (right-handed, scalar-first)."""
    w: float
    x: float
    y: float
    z: float

    # ---- bookkeeping ----
    def to_array(self) -> np.ndarray:
        return np.array([self.w, self.x, self.y, self.z])

    @staticmethod
    def from_array(a) -> "Quaternion":
        return Quaternion(float(a[0]), float(a[1]), float(a[2]), float(a[3]))

    def conjugate(self) -> "Quaternion":
        return Quaternion(self.w, -self.x, -self.y, -self.z)

    def normalize(self) -> "Quaternion":
        """Unit quaternion in canonical (w >= 0) form. Canonical form prevents
        the 'double-cover' sign flip from producing 360° angle discontinuities."""
        a = self.to_array()
        n = np.linalg.norm(a)
        if n < 1e-10:
            return Quaternion(1.0, 0.0, 0.0, 0.0)
        a = a / n
        if a[0] < 0:
            a = -a
        return Quaternion.from_array(a)

    def multiply(self, o: "Quaternion") -> "Quaternion":
        w1, x1, y1, z1 = self.w, self.x, self.y, self.z
        w2, x2, y2, z2 = o.w, o.x, o.y, o.z
        return Quaternion(
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2,
        )

    __mul__ = multiply  # syntactic sugar


# ---------------------------------------------------------------------------
# Relative-quaternion math
# ---------------------------------------------------------------------------
# DERIVATION (q rotates body→world, both IMU Y axes along bone toward palm):
#
#   W(t)  = q_u(t)^-1 * q_w(t)        # wrist orientation in upper-arm body frame
#   W_ref = q_u_ref^-1 * q_w_ref      # same, captured during N-pose
#   ΔW    = W_ref^-1 * W(t)
#         = q_w_ref^-1 * q_u_ref * q_u(t)^-1 * q_w(t)        (★ used below)
#
# At N-pose this collapses to identity. A pure pronation/supination of the
# wrist (rotation about the FOREARM long axis = wrist body Y) right-multiplies
# W(t) by R_y(α). Because R_y has only (w,y) components and the algebra of
# q1*q2 with q2 = (w2,0,y2,0) preserves the y/w ratio of q1, the swing-twist
# decomposition of ΔW around Y returns α exactly — *regardless* of the
# elbow flexion or global arm orientation. That is the orientation invariance.
#
# IMPORTANT: the existing code in the original main.py has this formula
# wrong (it returns q_u_ref^-2 at N-pose instead of identity). Fixing it
# makes both the bicep-curl ROM and the twist angle physically meaningful.
# ---------------------------------------------------------------------------
def relative_quaternion(q_upper: Quaternion, q_wrist: Quaternion,
                        q_upper_ref: Quaternion, q_wrist_ref: Quaternion) -> Quaternion:
    """ΔW = q_w_ref^-1 * q_u_ref * q_u^-1 * q_w   (see derivation above)."""
    return (q_wrist_ref.conjugate()
            .multiply(q_upper_ref)
            .multiply(q_upper.conjugate())
            .multiply(q_wrist)).normalize()


def twist_angle_y_deg(q: Quaternion) -> float:
    """Signed twist angle about the Y axis (forearm long axis) using
    swing-twist decomposition.  Returns degrees in (-180, 180].

    For unit q = (w, x, y, z) the twist component about Y has angle
    α = 2·atan2(y, w).  Because normalize() enforces w ≥ 0, the result
    lands cleanly in (-180°, 180°] without wrap-around."""
    angle = 2.0 * math.atan2(q.y, q.w)
    # Wrap to (-π, π]   (defensive — w≥0 already keeps us inside this band)
    while angle > math.pi:    angle -= 2.0 * math.pi
    while angle <= -math.pi:  angle += 2.0 * math.pi
    return math.degrees(angle)


def swing_angle_y_deg(q: Quaternion) -> float:
    """Magnitude of the swing component (rotation in the plane perpendicular
    to Y), i.e. elbow flexion angle when Y is along the bone.

    For the swing-twist split   q = swing · twist_y   on a unit quaternion,
    swing.w = sqrt(w² + y²), so the swing magnitude is
        2·acos( sqrt(w² + y²) ).
    Pure twist about Y returns 0; pure flexion about X or Z returns the
    full flexion angle. This *separates* bicep flexion from forearm twist."""
    cos_half = min(1.0, math.sqrt(q.w * q.w + q.y * q.y))
    return math.degrees(2.0 * math.acos(cos_half))


# Convenience: full magnitude (used for upper-arm stability scoring)
def total_angle_deg(q: Quaternion) -> float:
    return math.degrees(2.0 * math.acos(min(1.0, abs(q.w))))


# ===========================================================================
#                              REP SEGMENTATION
# ===========================================================================
def find_reps(signal, timestamps, min_peak_value=20.0, min_rep_duration_s=0.8,
              smoothing_window=0, min_prominence_frac=0.25):
    """Segment a continuous angle signal into individual reps.
    Works for bicep curl (unipolar) AND pronation/supination (bipolar) because
    we operate on |signal|. Each detected peak in |signal| becomes one rep
    (one neutral → extreme → neutral half-cycle)."""
    from scipy.signal import find_peaks as _find_peaks

    signal     = np.asarray(signal,     dtype=float)
    timestamps = np.asarray(timestamps, dtype=float)
    n = len(signal)
    if n < 5:
        return []

    dt_mean = float(np.mean(np.diff(timestamps))) if n > 1 else (1.0 / 15.0)

    # Auto smoothing: ~0.4 s window
    if smoothing_window == 0:
        target = max(5, int(round(0.4 / dt_mean)))
        smoothing_window = target if target % 2 == 1 else target + 1

    if n < smoothing_window * 2:
        return []

    kern = np.ones(smoothing_window) / smoothing_window
    sm   = np.convolve(np.abs(signal), kern, mode="same")
    sig_range = float(sm.max() - sm.min())
    if sig_range < 1e-6:
        return []

    min_dist_samples = max(1, int(min_rep_duration_s / dt_mean))
    prominence       = min_prominence_frac * sig_range

    peak_idxs, _ = _find_peaks(
        sm,
        height=min_peak_value,
        prominence=prominence,
        distance=min_dist_samples,
    )
    if len(peak_idxs) == 0:
        return []

    boundaries = np.concatenate([[0], peak_idxs, [n - 1]])
    reps = []
    for i, pk in enumerate(peak_idxs):
        L = int(boundaries[i])
        R = int(boundaries[i + 2])
        lv = int(L + np.argmin(sm[L : pk + 1]))
        rv = int(pk + np.argmin(sm[pk : R + 1]))
        if lv == pk or rv == pk:
            continue
        if (timestamps[rv] - timestamps[lv]) < min_rep_duration_s:
            continue
        reps.append((lv, pk, rv))

    # Non-overlap: when two overlap keep the higher peak
    filtered = []
    for r in reps:
        if not filtered or r[0] >= filtered[-1][2]:
            filtered.append(r)
        elif sm[r[1]] > sm[filtered[-1][1]]:
            filtered[-1] = r
    return filtered


# ===========================================================================
#                                  SCORING
# ===========================================================================
def score_rom(peak_value, target):
    return float(np.clip((peak_value / target) * 100.0, 0.0, 100.0))


def score_smoothness(signal, timestamps):
    """Dimensionless jerk smoothness, normalized by duration³ / amplitude²
    so the score is invariant to sample rate and rep magnitude."""
    if len(signal) < 8:
        return 50.0
    dt_v = np.diff(timestamps).clip(1e-6)
    v    = np.diff(signal) / dt_v
    dt_a = ((dt_v[:-1] + dt_v[1:]) / 2).clip(1e-6)
    a    = np.diff(v) / dt_a
    dt_j = ((dt_a[:-1] + dt_a[1:]) / 2).clip(1e-6)
    j    = np.diff(a) / dt_j
    if len(j) == 0:
        return 50.0
    T = float(timestamps[-1] - timestamps[0])
    A = float(np.max(signal) - np.min(signal))
    if A < 1e-6:
        return 50.0
    djerk = np.mean(np.abs(j)) * (T ** 3) / (A ** 2)
    return float(np.clip(100.0 * np.exp(-0.001 * djerk), 0.0, 100.0))


def score_tempo_bicep(timestamps, peak_local, ideal_ratio=2.0, tolerance=1.5):
    """Bicep curl: eccentric (lowering) should be ~2× concentric (lifting)."""
    if len(timestamps) < 4 or peak_local <= 0 or peak_local >= len(timestamps) - 1:
        return 50.0
    t_con = timestamps[peak_local] - timestamps[0]
    t_ecc = timestamps[-1] - timestamps[peak_local]
    if t_con < 1e-6:
        return 50.0
    ratio = t_ecc / t_con
    return float(np.clip(100.0 * max(0.0, 1.0 - abs(ratio - ideal_ratio) / tolerance),
                         0.0, 100.0))


def score_symmetry_pron_sup(twist_signal_seg, timestamps):
    """Pron/sup symmetry: in one rest→extreme→rest half-cycle,
    a clean movement has the peak near the temporal midpoint."""
    abs_sig = np.abs(np.asarray(twist_signal_seg, dtype=float))
    if len(abs_sig) < 3:
        return 50.0
    peak_idx = int(np.argmax(abs_sig))
    t_total = float(timestamps[-1] - timestamps[0])
    if t_total < 1e-6:
        return 50.0
    t_in  = float(timestamps[peak_idx] - timestamps[0])
    t_out = float(timestamps[-1] - timestamps[peak_idx])
    if min(t_in, t_out) < 1e-6:
        return 0.0
    ratio = min(t_in, t_out) / max(t_in, t_out)
    return float(np.clip(ratio * 100.0, 0.0, 100.0))


def score_compensation_stability(q_upper_segment) -> float:
    """ORIENTATION-INVARIANT compensation score.

    Penalizes upper-arm MOTION during the rep, NOT absolute deviation
    from N-pose. So if the user holds their arm overhead and twists, the
    raised position itself is not penalized — only shoulder motion during
    the twist is.

    Returned: 0 (no compensation, perfectly still upper arm)
              → 100 (heavy compensation, ≥20° of upper-arm motion).
    Caller converts to a 'stability score' via 100 - this value."""
    n = len(q_upper_segment)
    if n < 2:
        return 0.0
    q0 = q_upper_segment[0]
    devs = []
    for q in q_upper_segment:
        rel = q0.conjugate().multiply(q).normalize()
        devs.append(total_angle_deg(rel))
    rng = max(devs) - min(devs)
    return float(np.clip((rng / 20.0) * 100.0, 0.0, 100.0))


# ---------------------------------------------------------------------------
# Exercise configuration
# ---------------------------------------------------------------------------
EXERCISE_CONFIG = {
    "bicep_curl": {
        "signal_fn": swing_angle_y_deg,        # flexion only, twist isolated out
        "target":    125.0,
        "min_peak":  30.0,
        "weights":   (0.35, 0.25, 0.20, 0.20),
        "score_labels": ("ROM", "Smoothness", "Tempo", "Stability"),
    },
    "pronation_supination": {
        "signal_fn": twist_angle_y_deg,        # signed twist about forearm Y
        "target":    75.0,
        "min_peak":  15.0,
        "weights":   (0.35, 0.25, 0.25, 0.15),
        "score_labels": ("ROM", "Smoothness", "Symmetry", "Stability"),
    },
}


@dataclass
class RepResult:
    rep_index: int
    peak_value_deg: float
    rom_score: float
    smoothness_score: float
    tempo_sym_score: float
    compensation_score: float
    composite_score: float
    duration_s: float


class ExerciseScorer:
    def __init__(self, exercise: str):
        self.exercise = exercise
        self.cfg = EXERCISE_CONFIG[exercise]
        self.q_upper_ref: Optional[Quaternion] = None
        self.q_wrist_ref: Optional[Quaternion] = None
        self._q_upper_buf: List[Quaternion] = []
        self._timestamps:  List[float]      = []
        self._signal:      List[float]      = []
        self._rel_q_buf:   List[Quaternion] = []

    def calibrate(self, q_u: Quaternion, q_w: Quaternion):
        self.q_upper_ref, self.q_wrist_ref = q_u, q_w

    def add_sample(self, qu: Quaternion, qw: Quaternion, ts_ms: float) -> float:
        q_rel = relative_quaternion(qu, qw, self.q_upper_ref, self.q_wrist_ref)
        angle = self.cfg["signal_fn"](q_rel)
        self._rel_q_buf.append(q_rel)
        self._q_upper_buf.append(qu)
        self._timestamps.append(ts_ms / 1000.0)
        self._signal.append(angle)
        return angle

    def compute_scores(self) -> List[RepResult]:
        if not self._signal:
            return []
        sig = np.array(self._signal)
        ts  = np.array(self._timestamps)
        reps = find_reps(sig, ts, min_peak_value=self.cfg["min_peak"])

        results = []
        for i, (start, peak, end) in enumerate(reps):
            s_sig = sig[start : end + 1]
            s_ts  = ts[start : end + 1]
            pk_val = float(np.abs(sig[peak]))

            rom    = score_rom(pk_val, self.cfg["target"])
            smooth = score_smoothness(s_sig, s_ts)
            comp_pct = score_compensation_stability(self._q_upper_buf[start : end + 1])

            if self.exercise == "bicep_curl":
                tempo = score_tempo_bicep(s_ts, peak - start)
            else:
                tempo = score_symmetry_pron_sup(s_sig, s_ts)

            stability_score = 100.0 - comp_pct
            w = self.cfg["weights"]
            ovr = w[0] * rom + w[1] * smooth + w[2] * tempo + w[3] * stability_score

            results.append(RepResult(
                rep_index=i + 1,
                peak_value_deg=round(pk_val, 1),
                rom_score=round(rom, 1),
                smoothness_score=round(smooth, 1),
                tempo_sym_score=round(tempo, 1),
                compensation_score=round(stability_score, 1),
                composite_score=round(ovr, 1),
                duration_s=round(float(s_ts[-1] - s_ts[0]), 2),
            ))
        return results


# ===========================================================================
#                          ACTIVITY DETECTION (req 2)
# ===========================================================================
class TwistActivityDetector:
    """Orientation-invariant pronation/supination detector.

    Slides a `window_s` window over the (signed) twist-angle stream computed
    via swing-twist decomposition of the relative quaternion.  Because that
    angle is itself orientation-invariant, the detector inherits the property:
    it fires whether the arm is hanging down, raised overhead, or held at
    elbow 90°, as long as the wrist twists about the forearm axis.

    Detection rule:
        twist_range_in_window  ≥  range_threshold_deg
    (e.g. ≥30° of swing in 2.5 s of any sign pattern). Optional swing-stability
    gate ensures the user isn't simply throwing the whole arm around.

    Cooldown prevents the same continuous activity from firing repeatedly."""

    def __init__(self,
                 window_s: float = 2.5,
                 range_threshold_deg: float = 30.0,
                 max_swing_change_deg: float = 60.0,
                 cooldown_s: float = 1.5,
                 min_samples: int = 8):
        self.window_s            = window_s
        self.thr                 = range_threshold_deg
        self.swing_gate          = max_swing_change_deg
        self.cd                  = cooldown_s
        self.min_n               = min_samples
        self._buf: deque = deque()         # (t, twist, swing)
        self._last_fire = -1e9

    def reset(self):
        self._buf.clear()
        self._last_fire = -1e9

    def feed(self, t_s: float, twist_deg: float, swing_deg: float = 0.0
             ) -> Tuple[bool, float, float]:
        """Returns (fired_now, twist_range, swing_range_in_window)."""
        self._buf.append((t_s, twist_deg, swing_deg))
        cutoff = t_s - self.window_s
        while self._buf and self._buf[0][0] < cutoff:
            self._buf.popleft()

        if len(self._buf) < self.min_n:
            return False, 0.0, 0.0

        tw = np.fromiter((b[1] for b in self._buf), dtype=float)
        sw = np.fromiter((b[2] for b in self._buf), dtype=float)
        twist_range = float(tw.max() - tw.min())
        swing_range = float(sw.max() - sw.min())

        active   = twist_range >= self.thr
        clean    = swing_range <= self.swing_gate
        ready    = (t_s - self._last_fire) > self.cd
        fired    = active and clean and ready
        if fired:
            self._last_fire = t_s
        return fired, twist_range, swing_range


# ===========================================================================
#                          CALIBRATION & PLOTTING
# ===========================================================================
class CalibrationCollector:
    """Collects the average orientation during the steady portion of N-pose.

    Robustness:
      • Falls back to ALL collected samples if the sweet-spot window is empty
      • Validates that at least `min_samples` samples were averaged
      • Re-normalizes the averaged quaternion (averaging breaks unit norm)"""

    def __init__(self, window_s=10.0, crop_start_s=2.0, crop_end_s=8.0,
                 min_samples=10):
        self.window_s     = window_s
        self.crop_start_s = crop_start_s
        self.crop_end_s   = crop_end_s
        self.min_samples  = min_samples
        self._qu_acc, self._qw_acc = [], []
        self._qu_all, self._qw_all = [], []
        self.done = False
        self._result: Optional[Tuple[Quaternion, Quaternion]] = None

    def feed(self, rel_ts_ms: float, qu, qw) -> bool:
        if self.done:
            return True
        elapsed_s = rel_ts_ms / 1000.0

        self._qu_all.append(qu); self._qw_all.append(qw)
        if self.crop_start_s <= elapsed_s <= self.crop_end_s:
            self._qu_acc.append(qu); self._qw_acc.append(qw)

        if elapsed_s >= self.window_s:
            qu_src, qw_src = ((self._qu_acc, self._qw_acc)
                              if len(self._qu_acc) >= self.min_samples
                              else (self._qu_all, self._qw_all))
            if not qu_src:
                # last-ditch fallback — keep system alive
                qu_src, qw_src = [qu], [qw]

            self._result = (
                Quaternion.from_array(np.mean(qu_src, axis=0)).normalize(),
                Quaternion.from_array(np.mean(qw_src, axis=0)).normalize(),
            )
            self.done = True
            return True
        return False

    @property
    def result(self):
        return self._result


def plot_relative_quaternions(timestamps, rel_qs, exercise, signals=None):
    if not rel_qs:
        return
    data = np.array([[q.w, q.x, q.y, q.z] for q in rel_qs])
    ts = np.array(timestamps)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    axes[0].plot(ts, data[:, 0], label='w', linewidth=2)
    axes[0].plot(ts, data[:, 1], label='x', linestyle='--')
    axes[0].plot(ts, data[:, 2], label='y', linestyle='--')
    axes[0].plot(ts, data[:, 3], label='z', linestyle='--')
    axes[0].set_title(f"Relative Quaternion Components: "
                      f"{exercise.replace('_',' ').title()}")
    axes[0].set_ylabel("Component value"); axes[0].grid(alpha=0.3); axes[0].legend()

    if signals is not None:
        axes[1].plot(ts, signals, color='C3', linewidth=2,
                     label='angle signal (°)')
    axes[1].axhline(0, color='gray', linewidth=0.5)
    axes[1].set_xlabel("Time (s)"); axes[1].set_ylabel("Angle (°)")
    axes[1].grid(alpha=0.3); axes[1].legend()

    plt.tight_layout()
    fname = f"plot_{exercise}_{datetime.now().strftime('%H%M%S')}.png"
    plt.savefig(fname, dpi=110)
    print(f"Plot saved as {fname}")


# ===========================================================================
#                            EXECUTION MODES
# ===========================================================================
def process_existing_csv(file_path, exercise):
    """Replay a CSV recorded earlier through the (now-fixed) math pipeline."""
    scorer = ExerciseScorer(exercise)
    calib  = CalibrationCollector()

    with open(file_path, mode='r') as f:
        for row in csv.DictReader(f):
            ts = float(row['timestamp_ms'])
            qu = Quaternion(float(row['qu_w']), float(row['qu_x']),
                            float(row['qu_y']), float(row['qu_z']))
            qw = Quaternion(float(row['ql_w']), float(row['ql_x']),
                            float(row['ql_y']), float(row['ql_z']))
            phase = row['phase']

            if phase == 'calibration':
                calib.feed(ts, qu, qw)
            elif phase == 'recording':
                if scorer.q_upper_ref is None:
                    if calib.result is not None:
                        scorer.calibrate(*calib.result)
                    else:
                        continue
                scorer.add_sample(qu, qw, ts)
    return scorer


def run_offline(file_path, exercise):
    print(f"Processing existing file: {file_path}")
    scorer = process_existing_csv(file_path, exercise)
    results = scorer.compute_scores()
    if results:
        print("\nREP SUMMARY (FROM CSV):")
        for r in results:
            print(f"  Rep {r.rep_index}: Score {r.composite_score} | "
                  f"Peak {r.peak_value_deg}° | "
                  f"ROM {r.rom_score} Smooth {r.smoothness_score} "
                  f"Tempo/Sym {r.tempo_sym_score} Stable {r.compensation_score}")
        out = f"scores_offline_{exercise}_{datetime.now().strftime('%H%M%S')}.json"
        with open(out, 'w') as jf:
            json.dump([vars(r) for r in results], jf, indent=2)
        print(f"Scores saved to {out}")
        plot_relative_quaternions(scorer._timestamps, scorer._rel_q_buf,
                                  exercise, signals=scorer._signal)
    else:
        print("No reps detected in the CSV file.")


# ---------------------------------------------------------------------------
# Live BLE — score mode
# ---------------------------------------------------------------------------
async def main_live_score(exercise: str):
    if not _HAS_BLE:
        print("ERROR: ble_receiver module not available.")
        return

    listener = None
    if _HAS_KEYBOARD:
        listener = keyboard.Listener(on_press=on_press); listener.start()

    now_str = datetime.now().strftime('%Y%m%d_%H%M%S')
    csv_file  = f"imu_{exercise}_{now_str}.csv"
    json_file = f"scores_{exercise}_{now_str}.json"

    scorer = ExerciseScorer(exercise)
    calib  = CalibrationCollector()
    rx     = BLEReceiver()

    start_calib_ts: Optional[float] = None
    phase = "wait_for_c"
    last_pkt_t = time.time()

    try:
        await rx.start()
        print(f"\nExercise: {exercise.upper()} | Press 'c' to calibrate "
              f"(N-pose, hold 10s)")
        with open(csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp_ms",
                             "qu_w","qu_x","qu_y","qu_z",
                             "ql_w","ql_x","ql_y","ql_z",
                             "angle","phase"])

            async for ts_ms, qu, ql in rx.stream_aligned(rate_hz=15):
                # ---- BLE health watchdog ----
                now = time.time()
                if now - last_pkt_t > 2.0:
                    print("  [warn] BLE stream silent for >2 s, "
                          "possible packet drop")
                last_pkt_t = now

                global shared_key

                if phase == "wait_for_c":
                    if shared_key == 'c':
                        shared_key, phase, start_calib_ts = None, "calibration", ts_ms
                        print(">>> Calibration started — hold N-pose for 10 s")
                    continue

                rel_ts = ts_ms - start_calib_ts

                if phase == "calibration":
                    if calib.feed(rel_ts, qu, ql):
                        if calib.result is None:
                            print("ERROR: calibration produced no result. Restart.")
                            return
                        scorer.calibrate(*calib.result)
                        phase = "wait_for_s"
                        print(">>> Calibration complete. Press 's' to start exercise.")
                    writer.writerow([f"{rel_ts:.1f}", *qu, *ql, 0, "calibration"])

                elif phase == "wait_for_s":
                    if shared_key == 's':
                        shared_key, phase = None, "recording"
                        print(">>> Recording. Press Ctrl+C to finish.")
                    continue

                elif phase == "recording":
                    angle = scorer.add_sample(
                        Quaternion.from_array(qu),
                        Quaternion.from_array(ql),
                        rel_ts)
                    writer.writerow([f"{rel_ts:.1f}", *qu, *ql,
                                     f"{angle:.2f}", "recording"])
                    if int(rel_ts) % 500 < 70:
                        print(f"  t={rel_ts/1000:.1f}s  angle={angle:+6.1f}°")

    except (asyncio.CancelledError, KeyboardInterrupt):
        pass
    finally:
        try:    await rx.stop()
        except Exception: pass
        if listener: listener.stop()

        results = scorer.compute_scores()
        if results:
            print("\nREP SUMMARY:")
            for r in results:
                print(f"  Rep {r.rep_index}: Score {r.composite_score} | "
                      f"Peak {r.peak_value_deg}°")
            with open(json_file, 'w') as jf:
                json.dump([vars(r) for r in results], jf, indent=2)
            print(f"\nFiles saved: {csv_file}, {json_file}")
            plot_relative_quaternions(scorer._timestamps,
                                      scorer._rel_q_buf,
                                      exercise,
                                      signals=scorer._signal)
        else:
            print("No reps detected — no score file written.")


# ---------------------------------------------------------------------------
# Live BLE — pronation/supination DETECT mode (orientation-invariant)
# ---------------------------------------------------------------------------
async def main_live_detect():
    """Continuously prints YES whenever a 2-3-second wrist twist is detected,
    independent of the global arm posture."""
    if not _HAS_BLE:
        print("ERROR: ble_receiver module not available.")
        return

    listener = None
    if _HAS_KEYBOARD:
        listener = keyboard.Listener(on_press=on_press); listener.start()

    rx       = BLEReceiver()
    calib    = CalibrationCollector()
    detector = TwistActivityDetector(
        window_s=2.5, range_threshold_deg=30.0,
        max_swing_change_deg=60.0, cooldown_s=1.5)
    qu_ref: Optional[Quaternion] = None
    qw_ref: Optional[Quaternion] = None

    start_calib_ts: Optional[float] = None
    phase = "wait_for_c"
    last_print = 0.0

    try:
        await rx.start()
        print("\nMODE: PRONATION/SUPINATION DETECTION (orientation invariant)")
        print("Hold N-pose, press 'c' to calibrate.")

        async for ts_ms, qu_arr, ql_arr in rx.stream_aligned(rate_hz=15):
            global shared_key

            if phase == "wait_for_c":
                if shared_key == 'c':
                    shared_key, phase, start_calib_ts = None, "calibration", ts_ms
                    print(">>> Calibration started (hold N-pose 10 s)…")
                continue

            rel_ts = ts_ms - start_calib_ts
            qu = Quaternion.from_array(qu_arr)
            qw = Quaternion.from_array(ql_arr)

            if phase == "calibration":
                if calib.feed(rel_ts, qu_arr, ql_arr):
                    if calib.result is None:
                        print("ERROR: bad calibration. Restart."); return
                    qu_ref, qw_ref = calib.result
                    phase = "detecting"
                    print(">>> Calibrated. Detecting wrist twists…  "
                          "(Ctrl+C to exit)")
                continue

            elif phase == "detecting":
                q_rel = relative_quaternion(qu, qw, qu_ref, qw_ref)
                tw = twist_angle_y_deg(q_rel)
                sw = swing_angle_y_deg(q_rel)
                fired, tw_range, sw_range = detector.feed(rel_ts / 1000.0, tw, sw)

                # Live status (rate-limited so terminal stays readable)
                now = time.time()
                if now - last_print > 0.25:
                    last_print = now
                    sys.stdout.write(
                        f"\r  twist={tw:+6.1f}°  range(2.5s)={tw_range:5.1f}°  "
                        f"swing={sw:5.1f}°            ")
                    sys.stdout.flush()
                if fired:
                    print(f"\n  >>> YES — twist detected at t={rel_ts/1000:.1f}s "
                          f"(range={tw_range:.1f}°)")

    except (asyncio.CancelledError, KeyboardInterrupt):
        pass
    finally:
        try:    await rx.stop()
        except Exception: pass
        if listener: listener.stop()
        print("\nDetection ended.")


# ---------------------------------------------------------------------------
# Offline detect helper (handy for quickly verifying on a recorded CSV)
# ---------------------------------------------------------------------------
def run_offline_detect(file_path: str):
    print(f"Running detect on: {file_path}")
    calib    = CalibrationCollector()
    detector = TwistActivityDetector()
    qu_ref = qw_ref = None
    fires = 0

    with open(file_path) as f:
        for row in csv.DictReader(f):
            ts = float(row['timestamp_ms'])
            qu = Quaternion(float(row['qu_w']), float(row['qu_x']),
                            float(row['qu_y']), float(row['qu_z']))
            qw = Quaternion(float(row['ql_w']), float(row['ql_x']),
                            float(row['ql_y']), float(row['ql_z']))
            phase = row['phase']
            if phase == 'calibration':
                calib.feed(ts, qu.to_array(), qw.to_array())
            elif phase == 'recording':
                if qu_ref is None:
                    if calib.result is None: continue
                    qu_ref, qw_ref = calib.result
                q_rel = relative_quaternion(qu, qw, qu_ref, qw_ref)
                tw = twist_angle_y_deg(q_rel); sw = swing_angle_y_deg(q_rel)
                fired, tw_r, sw_r = detector.feed(ts / 1000.0, tw, sw)
                if fired:
                    fires += 1
                    print(f"  >>> YES at t={ts/1000:.2f}s "
                          f"(range={tw_r:.1f}°, swing={sw_r:.1f}°)")
    print(f"Total detection events: {fires}")


# ===========================================================================
#                                  CLI
# ===========================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exercise", "-e",
                        choices=list(EXERCISE_CONFIG.keys()),
                        default="bicep_curl",
                        help="Exercise to score.")
    parser.add_argument("--mode", "-m",
                        choices=["score", "detect"],
                        default="score",
                        help="score (default) | detect (pron/sup detector)")
    parser.add_argument("--file", "-f", type=str,
                        help="Path to an existing CSV to process offline.")
    args = parser.parse_args()

    if args.file:
        if not os.path.exists(args.file):
            print(f"Error: file {args.file} not found."); sys.exit(1)
        if args.mode == "detect":
            run_offline_detect(args.file)
        else:
            run_offline(args.file, args.exercise)
    else:
        if args.mode == "detect":
            asyncio.run(main_live_detect())
        else:
            asyncio.run(main_live_score(args.exercise))
