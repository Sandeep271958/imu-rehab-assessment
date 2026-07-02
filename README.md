# IMU-Based Rehabilitation Performance Assessment System

### Orientation-invariant joint kinematics and automated exercise scoring from two $30 wearable IMUs

[![Python](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)](#getting-started)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Hardware](https://img.shields.io/badge/hardware-Arduino%20Nano%2033%20BLE%20Sense%20Rev2-00979D)](#-how-it-works)
[![Course](https://img.shields.io/badge/IIT%20Madras-CS6651-9c2780)](docs/CS6651_Project_Report.pdf)

Two low-cost 9-DoF IMUs — one on the upper arm, one on the wrist — stream fused orientation quaternions over Bluetooth Low Energy to a Python host. The host computes the *relative* orientation between the two segments, which cancels out whatever the rest of the body is doing, and decomposes it into two clinically meaningful angles: elbow flexion/extension and forearm pronation/supination. Every repetition is segmented automatically and graded out of 100 across four biomechanical axes — range of motion, smoothness, tempo symmetry, and compensation — with no machine learning, no lab equipment, and no calibration beyond a 10-second neutral pose hold.

Built for **CS6651 – Recent Topics in IoT-Based Sensing**, Indian Institute of Technology, Madras.

![Bicep curl: relative quaternion components and derived elbow flexion angle](results/kinematics/bicep_curl_relative_quaternion.png)

## Table of Contents
- [Inspiration](#-inspiration)
- [Project Goals](#-project-goals)
- [The Solution — How We Solved It](#-the-solution--how-we-solved-it)
- [How It Works](#-how-it-works)
- [Results](#-results)
- [Repository Structure](#-repository-structure)
- [Getting Started](#-getting-started)
- [Real-World Impact](#-real-world-impact)
- [Limitations & Future Work](#-limitations--future-work)
- [References](#-references)
- [Authors](#-authors)
- [License](#-license)

---

## 💡 Inspiration

Post-operative rehabilitation for shoulder, elbow, and wrist injuries typically runs for months, and almost all of that time is spent at home, unsupervised, between clinic visits. Clinicians rely on goniometers and observational scoring during in-person appointments, but they have essentially no visibility into whether a patient is actually doing the prescribed exercises correctly at home — full range of motion, under control, without quietly substituting a shoulder shrug for an elbow bend. That adherence gap is a well-documented problem in the rehabilitation literature, and it's exactly the kind of thing cheap, ubiquitous sensors are good at closing.

The catch is that a joint angle is a *relative* quantity. Elbow flexion during a bicep curl only means something with respect to the upper arm — not with respect to gravity and magnetic north. A single wrist-worn IMU can't tell the difference between a patient rotating their forearm and a patient leaning their torso forward; both look like the same tilt to a lone sensor sitting in a world frame. That distinction — separating what the joint is doing from what the rest of the body is doing — became the central problem this project set out to solve, using two IMUs and closed-form quaternion algebra rather than a black box.

## 🎯 Project Goals

1. **Stream sensor-fused orientation** from two Arduino Nano 33 BLE Sense Rev2 nodes over BLE to a single Python host at an effective 15 Hz application rate, with offline CSV replay for repeatable development and demos.
2. **Derive an orientation-invariant kinematic model** that separates elbow flexion/extension (the *swing* component) from forearm pronation/supination (the *twist* component) out of a single relative quaternion.
3. **Build a posture-agnostic activity detector** for pronation/supination that needs zero calibration, working purely off body-frame angular rate.
4. **Design a four-pillar, clinically interpretable scoring rubric** — range of motion, jerk-based smoothness, tempo/symmetry, and a compensation penalty — that explains *why* a rep scored what it did, not just what the number was.
5. **Quantitatively validate** the IMU-derived elbow angle against an independent, vision-based ground truth (MediaPipe Pose) and characterize the agreement with Bland–Altman analysis.

## 🧩 The Solution — How We Solved It

### Why two sensors, not one
A single wrist IMU measures orientation relative to gravity and magnetic north — not relative to the upper arm. A patient leaning their torso forward and a patient flexing their elbow look almost identical to a lone distal sensor. Adding a second IMU on the upper arm and computing the *relative* orientation

$$q_{rel} = q_u^{-1} \otimes q_w$$

algebraically cancels any rotation shared by both sensors — trunk yaw, shoulder elevation, turning to face a different direction — leaving only the true inter-segment articulation. The upper-arm sensor does double duty: its own drift away from the calibrated rest pose becomes the compensation-penalty signal, catching the most common form of cheating (shrugging the shoulder or leaning instead of bending the elbow) with no extra hardware.

### Why quaternions, not Euler angles or raw sensor data
A raw accelerometer is corrupted by motion — a moving limb can look like a 30–60° tilt. Raw gyroscope integration drifts by degrees per minute. A lone magnetometer is disturbed by anything ferromagnetic within tens of centimetres. Each Arduino fuses all three on-device with a Madgwick gradient-descent filter — chosen over an equal-accuracy extended Kalman filter for its much lower compute cost on the Cortex-M4F. Quaternions were kept as the representation all the way through the host pipeline, rather than converted to Euler angles, because they have no gimbal-lock singularity — which matters directly here, since an overhead arm posture (used to test orientation invariance) is exactly where Euler angles misbehave.

### Why not machine learning
A learned regressor could probably map raw IMU streams to a score, but it fails three things this project cared about: it needs to be **interpretable** (a clinician has to be able to say *why* a rep lost points — "ROM fell 15° short," not just a number); it needs to work from the **first session** with a new patient (a 10-second N-pose hold, not hours of labelled training data); and it needs to be **debuggable live**, in front of an examiner. A closed-form kinematic pipeline, specified by about a dozen tunable constants, satisfies all three — nothing in the four-pillar rubric is a black box.

### Why MediaPipe Pose for validation, not a marker-based mocap rig
The clinical gold standard — Vicon/OptiTrack-style marker-based motion capture — needs a dedicated lab, a calibrated multi-camera rig, and a trained operator, none of which exist in a home-use scenario or a student project. A goniometer gives one validated instant, not a continuous trace. MediaPipe Pose, run on a single smartphone video, gave a continuous, independent angle trace at commodity cost — enough to check that the IMU-derived signal tracks an outside observer through an entire exercise, even if it isn't a lab-grade reference.

### Getting the algebra actually right
Two subtle bugs surfaced during development and are worth calling out, because they're the kind of thing that silently produces plausible-looking but wrong numbers. First, an early version of the N-pose reference formula in `main.py` didn't collapse to the identity quaternion at the calibration pose — it left a small residual rotation baked into every subsequent angle. Once the reference algebra was fixed (`ΔW = q_w,ref⁻¹ ⊗ q_u,ref ⊗ q_u⁻¹ ⊗ q_w`, collapsing to identity exactly at N-pose), both the ROM and the twist angle became physically meaningful. Second, in `accuracy_validation.py`, the overlap region between the IMU and video streams was originally computed *before* applying the cross-correlation lag shift, which let `np.interp` silently clamp out-of-range samples to a boundary value and corrupt the tail of the metrics. Recomputing the overlap window from the *shifted* IMU time axis fixed it. Both fixes are in this codebase; the comments documenting them are left in place deliberately.

## ⚙️ How It Works

### System Architecture

```mermaid
flowchart LR
    A["Upper-Arm IMU<br/>Nano 33 BLE Sense Rev2"] -->|"quaternion, ~50Hz BLE"| C["Python Host"]
    B["Wrist IMU<br/>Nano 33 BLE Sense Rev2"] -->|"quaternion, ~50Hz BLE"| C
    C -->|"decimate to 15Hz"| D["Relative Quaternion<br/>q_rel = inv(q_u) x q_w"]
    D --> E["N-Pose Calibration<br/>10s neutral hold"]
    E --> F["Swing-Twist Decomposition"]
    F --> G1["Elbow Flexion Angle"]
    F --> G2["Pronation / Supination Angle"]
    G1 --> H["Repetition Segmentation<br/>scipy find_peaks"]
    G2 --> H
    H --> I["Four-Pillar Scoring<br/>ROM . Smoothness . Tempo . Compensation"]
    I --> J1["CSV Log"]
    I --> J2["JSON Scores"]
    I --> J3["PNG Plot"]
```

**1. Sensing & fusion.** Each Arduino Nano 33 BLE Sense Rev2 carries a Bosch BMI270 6-axis IMU and a BMM150 magnetometer, sampled at 100 Hz and fused on-device into a unit quaternion by a Madgwick filter, then pushed over a custom BLE GATT characteristic. `ble_receiver.py` subscribes to both peripherals concurrently, oversamples at ~50 Hz per node, decimates to a steady 15 Hz application rate, and pairs samples by nearest host timestamp within a 20 ms tolerance — so a dropped BLE packet never opens a gap in the analysis. It also auto-reconnects with capped exponential backoff if a link drops.

**2. Cancelling the world.** Whatever rotation is common to both sensors — the trunk turning, the shoulder rising — cancels out of $q_{rel} = q_u^{-1} \otimes q_w$. What's left is purely the inter-segment articulation of the elbow/forearm complex.

**3. Anchoring to anatomy.** A 10-second neutral-pose hold at the start of each session (the inner 2–8 s window is quaternion-averaged to reject start/end transients) gives reference orientations $q^{ref}_u, q^{ref}_w$. Every subsequent angle is reported relative to this pose, so the joint quaternion is the identity — zero degrees — at rest, regardless of exactly how the straps were clipped on that day.

**4. Swing–twist decomposition.** The calibrated joint quaternion $q_m = (w, x, y, z)$ is split about the wrist sensor's own Y-axis, which is physically aligned with the radius, pointing toward the palm:

$$q_{twist} = \frac{(w,\ 0,\ y,\ 0)}{\sqrt{w^2+y^2}} \qquad\qquad q_{swing} = q_m \otimes q_{twist}^{-1}$$

$$\theta_{flex} = 2\cdot\mathrm{atan2}\!\left(\lVert v_{swing}\rVert,\ w_{swing}\right) \qquad\qquad \theta_{twist} = 2\cdot\mathrm{atan2}\!\left(y,\ w\right)$$

Because the twist axis is body-fixed rather than world-fixed, both angles stay correct no matter which way the arm is pointing — the same curl produces the same $\theta_{flex}$ trace seated, standing, or leaning. A hemisphere-continuity check (flip $q_t \to -q_t$ whenever consecutive samples' dot product goes negative) stops the filter's quaternion double-cover from showing up as spurious ±360° jumps.

**5. Segmenting repetitions.** The active angle signal (swing for curls, twist for pronation/supination) is smoothed with a centred moving average and fed to `scipy.signal.find_peaks` with minimum-amplitude, minimum-prominence, and minimum-distance constraints. Bicep curls are unipolar — bounded by consecutive valleys. Pronation/supination is bipolar, so each positive or negative half-cycle becomes its own directional rep, and the alternation itself feeds the tempo/symmetry score.

**6. The four-pillar score.** Every rep is graded out of 100:

| Pillar | What it measures | Formula |
|---|---|---|
| **ROM** | Peak angle vs. target | $S_{ROM} = 100 \cdot \min(1,\ \theta_{peak}/\theta_{tgt})$ |
| **Smoothness** | Jerk cost (minimum-jerk movement model) | $S_{smooth} = 100 \cdot e^{-J/J_0}$ |
| **Tempo / Symmetry** | Concentric : eccentric ratio vs. target 2:1 (1:1 for twist) | $S_{tempo} = 100 \cdot e^{-k_T\lvert\ln(T_e/T_c) - \ln 2\rvert}$ |
| **Compensation** | Peak upper-arm drift from N-pose | $S_{comp} = 100 \cdot \max(0,\ 1 - \delta_{peak}/\delta_{max})$ |

$$S = w_R S_{ROM} + w_S S_{smooth} + w_T S_{tempo} + w_C S_{comp}, \qquad (w_R, w_S, w_T, w_C) = (0.4,\ 0.2,\ 0.2,\ 0.2)$$

**7. Activity detection, orientation-invariant.** A separate mode continuously classifies whether the wearer is performing pronation/supination, without any calibration. A 2.5-second sliding window integrates body-frame angular rate about the twist axis ($\lvert\omega_y\rvert$) against the perpendicular axes ($\omega_x, \omega_z$); the detector fires only when twist activity is sustained *and* dominant over off-axis motion — which is what lets it stay silent during a pure shoulder rotation.

**8. Live vs. offline — one kernel.** Live mode subscribes to both BLE peripherals, runs the N-pose calibration, and scores in real time. Offline mode (`--file`) replays a previously logged CSV through the identical scoring kernel — used for development, and for demos where BLE can't be trusted. Both paths produce numerically identical scores.

## 📊 Results

### Bicep Curl

![Bicep curl relative quaternion and elbow flexion angle](results/kinematics/bicep_curl_relative_quaternion.png)

Six repetitions, peak elbow flexion between 131° and 174°. Per-rep four-pillar scores from [`results/scores/scores_bicep_curl_20260508_132828.json`](results/scores/scores_bicep_curl_20260508_132828.json):

| Rep | Peak (°) | Duration (s) | ROM | Smoothness | Tempo/Sym | Compensation | **Composite** |
|---|---|---|---|---|---|---|---|
| 1 | 165.0 | 23.55 | 100.0 | 34.8 | 6.2 | 0.0 | **44.9** |
| 2 | 173.7 | 14.43 | 100.0 | 68.6 | 40.6 | 12.5 | **62.8** |
| 3 | 155.0 | 10.11 | 100.0 | 80.4 | 48.8 | 0.0 | **64.9** |
| 4 | 154.1 | 10.59 | 100.0 | 78.3 | 34.4 | 37.4 | **68.9** |
| 5 | 135.0 | 11.07 | 100.0 | 71.1 | 60.8 | 18.6 | **68.7** |
| 6 | 131.1 | 11.01 | 100.0 | 65.9 | 87.2 | 3.9 | **69.7** |

Rep 1 alone shows the rubric earning its keep: ROM is a perfect 100 — full range was achieved — but a 23.5 s duration and a smoothness score of 34.8 flag a slow, uncontrolled first repetition. A single composite number would have hidden exactly that.

### Pronation / Supination

![Pronation-supination relative quaternion and twist angle](results/kinematics/pronation_supination_relative_quaternion.png)

Twist angle swung between roughly −80° (full pronation) and +80° (full supination) — a ~160° excursion, consistent with the published functional range of forearm rotation. Because the signal crosses zero twice per cycle, each half-cycle is scored as its own directional rep, from [`results/scores/scores_pronation_supination_20260508_133553.json`](results/scores/scores_pronation_supination_20260508_133553.json):

| Rep | Peak (°) | Duration (s) | ROM | Smoothness | Tempo/Sym | Compensation | **Composite** |
|---|---|---|---|---|---|---|---|
| 1 | 56.7 | 10.74 | 75.5 | 67.1 | 41.0 | 0.0 | **53.5** |
| 2 | 34.6 | 4.91 | 46.2 | 81.0 | 90.8 | 10.8 | **60.7** |
| 3 | 42.1 | 4.35 | 56.1 | 95.2 | 66.6 | 42.8 | **66.5** |
| 4 | 41.1 | 4.08 | 54.8 | 89.6 | 65.7 | 0.0 | **58.0** |
| 5 | 40.9 | 4.20 | 54.5 | 94.0 | 55.5 | 65.2 | **66.2** |

### Validation Against Vision Ground Truth

The IMU-derived elbow flexion angle was benchmarked against MediaPipe Pose landmarks extracted from a synchronized side-on smartphone video (`accuracy_validation.py`), cross-correlated to recover the ~20 s lag introduced by the IMU's N-pose calibration phase, then resampled to a common 30 Hz clock and compared sample-by-sample over the post-shift overlap region (72.9 s, 2,188 paired samples):

| Metric | Value |
|---|---|
| Mean Absolute Error (MAE) | 22.0° |
| RMSE | 24.6° |
| Bias (mean signed error) | +5.6° |
| SD of error | 24.0° |
| Pearson correlation *r* | 0.963 |
| 95% Limits of Agreement | [−41.4°, +52.6°] |
| Maximum absolute error | 52.6° |
| Per-rep peak ROM error (mean ± SD) | −28.9° ± 18.7° |

![Time-aligned bicep flexion comparison](results/validation/timeseries.png)
![Bland–Altman plot](results/validation/bland_altman.png)

A Pearson correlation above 0.96 means the *shape* of the motion is well captured — the larger point-wise MAE is dominated by three separable, identified error sources: a constant N-pose calibration offset (the bias term), sub-second timing jitter on the steep concentric/eccentric ramps, and a progressive on-device quaternion integration drift that grows across the session (rep-1 IMU/video peak difference ≈ −2°, rep-6 difference ≈ −31°). Restricting the analysis to the first four repetitions — before drift exceeds 25° — tightens this to MAE = 17.3°, *r* = 0.981. The raw per-sample errors behind these plots are in [`results/validation/errors.csv`](results/validation/errors.csv).

### Orientation Invariance

The same bicep curl was performed upright facing the camera, rotated 90° relative to the camera, and leaning 30° forward; the same pronation/supination motion was performed with the arm at the side, at 90°, and overhead. In every case the relative-quaternion pipeline produced matching angle traces (peaks within a few degrees of each other) and matching four-pillar scores (within a few points out of 100) — confirming the central design goal: the score reflects the joint, not the patient's posture in the room.

## 📁 Repository Structure

```
imu-rehab-assessment/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── src/
│   ├── main.py                  # CLI entry point — live/offline scoring & twist detection
│   ├── ble_receiver.py          # Dual-BLE client: scan, reconnect, time-aligned quaternion pairs
│   └── accuracy_validation.py   # MediaPipe extraction, cross-correlation sync, Bland–Altman
├── data/
│   ├── trial1.csv               # Logged session — 5 detected reps
│   └── trial2.csv               # Logged session — 6 reps; the trial validated in Results
├── results/
│   ├── kinematics/
│   │   ├── bicep_curl_relative_quaternion.png
│   │   └── pronation_supination_relative_quaternion.png
│   ├── validation/
│   │   ├── bland_altman.png
│   │   ├── timeseries.png
│   │   └── errors.csv
│   └── scores/
│       ├── scores_bicep_curl_20260508_132614.json
│       ├── scores_bicep_curl_20260508_132828.json
│       └── scores_pronation_supination_20260508_133553.json
└── docs/
    └── CS6651_Project_Report.pdf   # Full write-up: derivations, limitations, commercial comparison
```

> **Note:** the Arduino firmware sketch referenced in `ble_receiver.py` (`NanoArm_IMU.ino` — on-device Madgwick fusion and the BLE GATT service) isn't part of this snapshot; this repository covers the host-side pipeline.

## 🚀 Getting Started

### Hardware
- 2× Arduino Nano 33 BLE Sense **Rev2** (nRF52840 + BMI270 + BMM150)
- Arm/wrist straps, with each board's Y-axis aligned distally along the bone (see report Fig. 1)
- A host machine with Bluetooth Low Energy support

### Software setup
```bash
git clone https://github.com/Sandeep271958/imu-rehab-assessment.git
cd imu-rehab-assessment
pip install -r requirements.txt
```

### Usage

```bash
cd src

# Live session, bicep curl (default exercise), scoring mode (default)
python main.py

# Live session, pronation/supination
python main.py --exercise pronation_supination

# Live, orientation-invariant twist detector (prints YES/silent, no scoring)
python main.py --mode detect

# Replay a previously recorded session offline through the same scoring kernel
python main.py --file ../data/trial2.csv --exercise bicep_curl

# Validate the IMU elbow-flexion trace against a synced smartphone video
python accuracy_validation.py --video path/to/session.mp4 \
                               --csv ../data/trial2.csv \
                               --out ../results/validation
```

Each scored session writes three artefacts next to where it's run: a raw CSV log (quaternions + derived angle + phase), a per-repetition JSON score file, and a Matplotlib PNG of the relative-quaternion components and derived angle. `accuracy_validation.py` additionally exposes `--manual-lag-s` and `--imu-trim-start` for cases where automatic cross-correlation sync needs a hand. Run either script with `--help` for the complete flag list.

## 🌍 Real-World Impact

- **Closing the home-adherence gap.** The core clinical problem — no objective feedback once a patient leaves the clinic — is exactly what this system targets. Longitudinal CSV/JSON logs give a physiotherapist an audit trail of ROM, tempo, and compensation across weeks, not just a single in-clinic snapshot.
- **Telehealth and low-resource settings.** A ~$30-per-node sensor pair and a laptop are a fraction of the cost and footprint of a clinical mocap rig, making objective kinematic feedback viable in rural clinics, home health, and other settings that could never justify a lab-grade system.
- **Explainable, not just accurate.** Because every score decomposes into ROM/smoothness/tempo/compensation, a clinician — or the patient — can see *why* a rep scored what it did, which matters as much for trust and adoption as raw accuracy does.
- **A reusable kinematic kernel.** The relative-quaternion + swing–twist core doesn't know it's scoring an elbow. The same two-sensor pattern re-points at the shoulder, wrist, hip, or knee with a new decomposition axis and a new set of constants — the segmentation, calibration, and scoring code is untouched.
- **A cheaper reference for research and teaching.** Positioned next to commercial platforms like Xsens MVN or STT iSens, this system trades top-end sample rate and clinical certification for open, inspectable code at an order-of-magnitude lower cost — useful as a teaching platform or a first-pass research tool before committing to lab-grade hardware.
- **Beyond rehab.** The same orientation-invariant, two-IMU pattern applies anywhere a joint angle needs to be measured independent of the wearer's global posture: sports biomechanics and coaching, ergonomics/RSI prevention in manual-labor and desk settings, and mobility or fall-risk screening in elderly care.

## 🚧 Limitations & Future Work

- **Consumer-grade drift.** The BMI270's ~1°/s zero-rate offset (plus thermal drift) accumulates over long sessions; the relative-quaternion formulation cancels most of it since both sensors drift similarly, but not all of it.
- **Magnetometer sensitivity.** The BMM150 can be disturbed by ferromagnetic objects within tens of centimetres — laptops, steel furniture, even a shielded USB cable.
- **Single-trial, 2-D vision validation.** MediaPipe Pose from one camera angle is accessible and reproducible, but it isn't a marker-based clinical gold standard, and the validation reported here is one trial, six reps.
- **Per-session calibration.** Removing and re-strapping the sensors requires a fresh 10 s N-pose capture; soft-tissue artefact (skin sliding over bone during fast contractions) isn't modelled.
- **Planned next steps:** clinical validation against goniometry and expert scoring with a physiotherapy department; extending the exercise library to shoulder flexion/abduction, internal/external rotation, and wrist radial/ulnar deviation with the same relative-quaternion kernel; a mobile front-end for patient-facing biofeedback and clinician-facing longitudinal dashboards.

## 📚 References

1. S. O. H. Madgwick, A. J. L. Harrison, R. Vaidyanathan, "Estimation of IMU and MARG orientation using a gradient descent algorithm," *ICORR*, 2011.
2. J. Diebel, "Representing attitude: Euler angles, unit quaternions, and rotation vectors," Stanford Univ., Tech. Rep., 2006.
3. K. Shoemake, "Animating rotation with quaternion curves," *ACM SIGGRAPH Comput. Graph.*, 1985.
4. S. Patel, H. Park, P. Bonato, L. Chan, M. Rodgers, "A review of wearable sensors and systems with application in rehabilitation," *J. NeuroEng. Rehabil.*, 2012.
5. D. Roetenberg, H. Luinge, P. Slycke, "Xsens MVN: Full 6DOF human motion tracking using miniature inertial sensors," Xsens Technologies, Tech. Rep., 2009.
6. T. Flash, N. Hogan, "The coordination of arm movements: an experimentally confirmed mathematical model," *J. Neurosci.*, 1985.
7. P. Virtanen et al., "SciPy 1.0: fundamental algorithms for scientific computing in Python," *Nature Methods*, 2020.
8. V. Bazarevsky, I. Grishchenko, K. Raveendran, T. Zhu, F. Zhang, M. Grundmann, "BlazePose: On-device real-time body pose tracking," *CVPR Workshop*, 2020.

The full 18-entry reference list is in [`docs/CS6651_Project_Report.pdf`](docs/CS6651_Project_Report.pdf).

## 👥 Authors

- **Mourya Sai Sandeep** (EE22B045) — [GitHub](https://github.com/Sandeep271958) · [LinkedIn](https://www.linkedin.com/in/mourya-sai-sandeep-yanamadala-662549259)
- **Jaya Vishnavi N** (CS22B021)

Built for *CS6651 – Recent Topics in IoT-Based Sensing*, Indian Institute of Technology, Madras.

## 📄 License

Released under the [MIT License](LICENSE).
