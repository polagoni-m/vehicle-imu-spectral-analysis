# vehicle-imu-spectral-analysis

Spectral analysis, time–frequency analysis and digital filter design on **lab-recorded
vehicle IMU data**: a ~15-minute city drive and a ~2-minute "driving in circles" run that I
recorded myself with a VectorNav VN-100 IMU (40 Hz) and a GPS receiver (1 Hz) on a car, as part
of a university robotics sensing lab course (Northeastern EECE 5554, 2024).

The original course work (MATLAB) only integrated, smoothed and fused the signals. This
repository goes back to the same raw recordings and asks signal-processing questions: what does
the spectrum actually contain, how does it change over time, which filter should be used, what does
the filter cost in delay, and does filtering help the quantities that are computed from the data.

Everything is NumPy / SciPy / matplotlib. Every number below is produced by
`scripts/extract.py` and `scripts/analyze.py` and saved under [`results/`](results/)
(`extract_report.json`, `metrics.json`, `summary.md`).

## Data

| file | content |
|---|---|
| `data/drive.npz` (1.3 MB) | 36,799 IMU samples (919.95 s) + 920 GPS fixes |
| `data/circles.npz` (0.18 MB) | 4,551 IMU samples (113.75 s) + 114 GPS fixes |

* **Provenance.** Recorded by the author on a car in a university lab course; ROS 2 bags written
  by the course's own serial drivers. IMU: VN-100 `$VNYMR` output (yaw/pitch/roll, magnetometer,
  accelerometer, gyro) at 40 Hz. GPS: UTM position at 1 Hz.
* **Extraction.** `scripts/extract.py` reads the sqlite3 bags directly (a small CDR decoder in
  `imu_spectral/bag.py`, no ROS install needed). Every IMU message also carries the raw ASCII
  `$VNYMR` sentence, which is used as a cross-check: 0 bad checksums, and the decoded gyro /
  accel fields equal the sentence values exactly (max abs difference 0.0); magnetometer is stored
  in tesla (sentence is in gauss, ratio 10,000).
* **Privacy.** Absolute position is not stored: GPS easting/northing are relative to the first fix
  (GPS altitude is kept as recorded; the analysis does not use it).
* **Axes.** VN-100 body frame, x forward, y right, z down (accel z ≈ −9.7 m/s² at rest).

### Timing check (`results/extract_report.json`)

| | drive | circles |
|---|---|---|
| IMU mean rate (header stamps) | 39.99999 Hz | 39.9997 Hz |
| IMU interval median / std | 25.00 ms / 0.24 ms | 25.00 ms / 0.27 ms |
| IMU interval min / max | 23.0 / 27.3 ms | 22.5 / 26.8 ms |
| gaps > 37.5 ms (1.5 × nominal) | 0 | 0 |
| GPS mean rate, gaps > 1.5 s | 1.00001 Hz, 0 | 1.0002 Hz, 0 |

There are no dropped samples, and the interval jitter (99th percentile 1.0 ms, extremes 22.5–27.3 ms)
looks like host-side timestamping of a fixed-rate serial stream, so the analysis treats the IMU as uniformly sampled at 40 Hz (Nyquist 20 Hz).

## Methods

| step | what | where |
|---|---|---|
| segmentation | "stopped": GPS speed < 0.3 m/s within ±3 s and 2 s rolling std of yaw rate < 0.005 rad/s; "moving": GPS speed > 3 m/s within ±2 s; runs ≥ 10 s. Gives 5 stops (152.6 s) and 8 moving runs (185.0 s); circles run: 71.25 s moving | `imu_spectral/segments.py` |
| PSD | Welch, Hann window, 10 s segments (0.1 Hz resolution), 50 % overlap, averaged over all segments of a class; band RMS by integrating the PSD | `dsp.welch_psd_segments`, `dsp.band_power` |
| spectrogram | STFT (`scipy.signal.ShortTimeFFT`), Hann 4 s window, 1 s hop, one-sided PSD scaling | `dsp.stft_spectrogram` |
| FIR | window method, Hamming, 129 taps, cutoff 2 Hz (Kaiser formula asks for 127 taps for 53 dB / 1 Hz transition) | `dsp.design_fir_lowpass` |
| IIR | Butterworth order 4, cutoff 2 Hz, second-order sections | `dsp.design_butter_lowpass` |
| causal vs zero-phase | `lfilter`/`sosfilt` vs `filtfilt`/`sosfiltfilt`; lag measured by cross-correlation | `dsp.apply_*`, `dsp.estimate_lag_s` |
| magnetometer calibration | least-squares ellipse fit (hard + soft iron) on the circles run, applied to the drive | `dsp.fit_ellipse_calibration` |
| yaw fusion | first-order complementary filter (the original lab's idea) and a 2-state Kalman filter [yaw, gyro bias] with magnetometer yaw as the measurement | `imu_spectral/yaw.py` |

## Results

### 1. Spectra: stopped vs driving vs circles

![PSD accel](results/figures/psd_accel.png)

RMS (from the Welch PSD, 0.05–19.5 Hz) and the median PSD level in 5–19.5 Hz, shown as
√PSD. While stopped this level is the sensor noise floor plus whatever the idling car adds; while
moving it is dominated by vibration.

| axis | stopped RMS | stopped √PSD (5–19.5 Hz) | driving RMS | driving √PSD (5–19.5 Hz) | circles RMS |
|---|---|---|---|---|---|
| ax [m/s²] | 0.0204 | 0.0038 /√Hz | 0.310 | 0.039 /√Hz | 0.181 |
| ay [m/s²] | 0.0184 | 0.0034 /√Hz | 0.550 | 0.063 /√Hz | 0.364 |
| az [m/s²] | 0.0283 | 0.0060 /√Hz | 0.329 | 0.049 /√Hz | 0.177 |
| gx [rad/s] | 0.0010 | 1.5e-4 /√Hz | 0.042 | 2.4e-3 /√Hz | 0.015 |
| gy [rad/s] | 0.0017 | 3.6e-4 /√Hz | 0.032 | 3.3e-3 /√Hz | 0.015 |
| gz [rad/s] | 0.00068 | 1.5e-4 /√Hz | 0.026 | 5.9e-4 /√Hz | 0.035 |

What the data shows (full table with band RMS and peak lists in `results/summary.md`):

* **Moving raises the 5–19.5 Hz √PSD level 8–19× on the accelerometer axes and 4–15× on the
  gyro axes** (amplitude ratios of the table above). The noise floor measured while stopped is therefore not what limits a filter
  design during driving; vibration is.
* **az and ay while driving have a peak at 1.7 Hz** (12.3 dB and 10.7 dB prominence; az circles:
  1.5 Hz). A 1–2 Hz vertical peak is in the range usually quoted for a car body bouncing on
  its suspension, but I have no suspension data to confirm that this is the cause.
* **ay while driving carries a broad 5–10 Hz hump** (band RMS 0.355 m/s², larger than the 0.5–2 Hz
  band, 0.225 m/s²), with a local peak at 7.8 Hz. Its source is not identified.
* **While stopped there are narrow lines**: ay at 2.8–3.0 Hz in all five stops; ax at a frequency
  that changes from stop to stop (4.4, 3.8, 3.4, 3.2, 3.0 Hz); az at 5.6 Hz in the last stop
  (10.2 dB over the median). Narrow lines that shift between stops suggest rotating machinery
  (for example engine idle), but engine speed was not logged, and because 40 Hz output only
  resolves up to 20 Hz, a higher true frequency folded down by aliasing cannot be ruled out.
* Above ~5 Hz the stopped accel spectra are close to flat (white), which is what the filter
  results in section 3 rely on.

### 2. Time–frequency structure of the drive

![spectrogram](results/figures/spectrogram_drive.png)

The spectrogram turns "moving vs stopped" into a picture: broadband energy switches on and off
with the GPS speed, and the narrow idle-time lines are visible as horizontal bars during the stops
(e.g. ax ≈ 4.4 Hz at 105–146 s, az ≈ 5.6 Hz at 810–850 s). Per STFT frame (920 frames):

| signal | Pearson r, speed vs log power 5–19.5 Hz | median 5–19.5 Hz power, moving / stopped | Pearson r, speed vs log power 0.5–5 Hz |
|---|---|---|---|
| az | 0.854 | 41.8× | 0.734 |
| ax | 0.800 | 63.9× | 0.468 |
| gz | 0.761 | 17.0× | 0.669 |

### 3. Filter design and what filtering buys

![filter responses](results/figures/filter_response.png)

| | FIR (Hamming, 129 taps) | Butterworth (order 4) |
|---|---|---|
| gain at 2 Hz cutoff | −6.01 dB (window method puts −6 dB at fc) | −3.01 dB |
| stop band | ≤ −55.1 dB for f ≥ 3 Hz | −33.4 dB at 5 Hz, −64.0 dB at 10 Hz |
| group delay (causal) | 1.600 s, constant (linear phase) | 0.21 s at 0.1 Hz, 0.24 s at 1 Hz, peak 0.31 s in the pass band |
| measured lag of causal output vs zero-phase output (yaw rate, moving) | 1.55 s | 0.175 s |
| zero-phase (`filtfilt`) | 0 lag, magnitude squared (−12 dB at fc) | 0 lag, magnitude squared (−6 dB at fc) |

**Noise reduction while stopped** (std after removing each stop's own mean; 5 s trimmed at both
ends of each stop; zero-phase filters):

| axis | raw std | FIR → | Butterworth → | variance reduction |
|---|---|---|---|---|
| ax [m/s²] | 0.0210 | 0.0062 | 0.0062 | 10.6 dB / 10.6 dB |
| ay [m/s²] | 0.0188 | 0.0060 | 0.0060 | 9.96 dB / 9.89 dB |
| az [m/s²] | 0.0294 | 0.0086 | 0.0087 | 10.7 dB / 10.6 dB |
| gx [rad/s] | 0.00100 | 0.00062 | 0.00061 | 4.20 dB / 4.28 dB |
| gy [rad/s] | 0.00176 | 0.00061 | 0.00061 | 9.21 dB / 9.28 dB |
| gz [rad/s] | 0.00069 | 0.00026 | 0.00026 | 8.55 dB / 8.53 dB |

For white noise, an ideal 2 Hz low-pass at 40 Hz would give 10·log10(20/2) = 10 dB; integrating
|H|⁴ of these two zero-phase filters gives 10.5 dB for both (`white_noise_variance_reduction_db_zero_phase`
in `metrics.json`). The accelerometers are close to that (ay a little below); the gyros get less, meaning more of their stopped-car variance sits below 2 Hz
(gx most of all).

**Effect on a derived quantity: lateral acceleration vs yaw rate × speed.** For a car turning
without slip, lateral acceleration ≈ yaw rate × forward speed. Using raw `gz` × GPS speed as the
reference and fitting `ay ≈ k·(gz·v) + c` over the moving segments:

| ay used | Pearson r | residual RMS [m/s²] | explained / residual variance |
|---|---|---|---|
| raw | 0.392 | 0.558 | −7.40 dB |
| FIR, zero-phase | **0.630** | **0.295** | −1.83 dB |
| Butterworth, zero-phase | 0.626 | 0.297 | −1.90 dB |
| Butterworth, causal | 0.620 | 0.319 | −2.04 dB |
| FIR, causal | 0.444 | 0.403 | −6.09 dB |

Low-passing `ay` almost halves the residual. The causal FIR loses most of that gain because its
1.6 s delay misaligns `ay` with the reference; the causal Butterworth (≈0.2 s delay) loses only a
little. That is the practical form of the causal vs zero-phase trade-off: zero-phase is free
offline but cannot run in real time, a linear-phase FIR delays everything by (N−1)/2 samples, and
a low-order IIR has a short delay that varies with frequency. The fitted gain is 0.80, not 1;
GPS speed error, the sensor's mounting and road bank angle could each explain part of that, and I
have not separated them.

![before/after](results/figures/filter_before_after.png)

**Effect on integrated quantities: little.** Integration is already a strong low-pass, so
filtering before integrating barely matters:

* yaw from integrating `gz`: max difference between raw and low-passed rate = 0.119° over the drive;
* forward velocity from integrating `ax` with zero-velocity updates at the stops: RMSE vs GPS speed
  1.498 m/s with or without the low-pass (max difference 0.043 m/s; ZUPT setup described below).

What does matter is the accelerometer bias. The mean of `ax` differs from stop to stop
(−0.112 to +0.124 m/s², std 0.082 m/s²), most likely because gravity leaks into x when the car
stands on a slope. Removing the bias measured at the first stop and integrating for 815 s gives
24.5 m/s RMSE (final velocity −45.8 m/s); simply integrating the raw signal happens to give
2.41 m/s; re-estimating the bias at each stop and forcing zero velocity while stopped (ZUPT)
gives 1.498 m/s. This ZUPT variant is offline and not IMU-only: the stop times come from the
GPS-based segmentation, and the drift between two stops is removed linearly using the time the
next stop begins, which a real-time filter would not know.

![velocity](results/figures/velocity.png)

### 4. Yaw: gyro, magnetometer, complementary filter, Kalman filter

The magnetometer was calibrated on the circles run (ellipse fit; hard-iron centre −2.99, −0.67 µT;
radius coefficient of variation 0.105 → 0.042). On the drive the corrected field radius still
varies by 9.9 %, so the in-car field is disturbed beyond what the calibration removes.

Heading reference: GPS course over ground at 1 Hz, used only when GPS speed > 3 m/s
(248 samples). It is not ground truth (GPS position noise, and course ≠ heading when the car
slips). Each estimate's constant offset (declination plus mounting) is removed before computing
the RMS error.

| estimator | RMS vs GPS course |
|---|---|
| VN-100 on-board yaw (its own fusion, for reference) | 4.87° |
| complementary, τ = 50 s | 5.79° |
| gyro integration only (bias from first stop) | 5.98° |
| Kalman, R = (5°)², bias random walk 1e-12 | 6.20° |
| complementary, τ = 10 s | 6.26° |
| Kalman, R = (20°)² | 6.36° |
| complementary, τ = 1.6 s (≈ the 0.1 Hz crossover of the original lab) | 6.86° |
| Kalman, R = (5°)² | 6.91° |
| Kalman, R from stopped magnetometer noise (1.72°)² | 7.22° |
| magnetometer, low-passed 2 Hz | 7.54° |
| magnetometer, raw | 7.64° |

Result, stated plainly: on this 15-minute drive **my fusion filters did not beat integrating the
gyro alone**, and the more a filter trusted the magnetometer, the worse it did. Low-passing the
magnetometer only removes its fast noise (stopped std 1.72° → 1.33°); its error while driving
is slow (the car's own field changing, nearby traffic and structures, no tilt compensation), and
no low-pass can remove that. The Kalman filter shows the same thing: after its start-up transient
its bias estimate wanders over −0.015 to +0.036 rad/s with R from the stopped noise and −0.009 to
+0.015 rad/s with R = (5°)² (after the first 60 s; final values 0.0032–0.0061 rad/s), while the
yaw-rate mean at the five stops stays between −0.0008 and +0.0002 rad/s.
The filter is reading slow magnetometer error as gyro bias. Freezing the bias (random walk 1e-12)
helps, 6.91° → 6.20°. The gyro is good enough that 15 minutes of pure integration stays at
5.98° RMS against the (noisy) GPS course. Over a longer drive gyro drift grows, so the balance
would change.

![yaw](results/figures/yaw_estimators.png)

## Limitations

* One drive (~15 min, max 9.0 m/s, city streets) and one circles run, one car, one mounting. No
  repeat runs, so there are no confidence intervals across drives.
* 40 Hz output means nothing above 20 Hz is observed. Engine and road vibration above that is
  either filtered inside the sensor or aliased into 0–20 Hz; I cannot tell which from this data.
* No ground truth: GPS speed and course are noisy 1 Hz references, and the VN-100's own yaw uses
  the same magnetometer.
* Peaks are reported as measured. Physical explanations (suspension bounce, engine idle) are
  candidates, not conclusions. Engine speed, suspension and road data were not recorded.
* Stopped segments are found from GPS speed and gyro activity. The engine state during stops was
  not logged (presumably idling at lights).
* Magnetometer heading is not tilt-compensated.
* GPS is used for more than the reference: it finds the stops, so the initial gyro bias, the
  "R from stopped noise" setting and the ZUPT timing all depend on it, and each yaw estimator's
  constant offset is fitted against the GPS course before its RMS is computed. The yaw fusion
  itself (complementary and Kalman) runs on gyro and magnetometer only.

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest -q                     # 29 tests: synthetic-signal checks + committed extract
python scripts/analyze.py     # regenerates results/ from data/*.npz (~10 s on a laptop CPU)
# optional, needs the original bags (not in the repo):
python scripts/extract.py --bag-dir <folder with data_driving_0.db3, data_going_in_circles_0.db3>
```

The tests check the DSP code on known inputs: sine amplitude recovery from the windowed FFT;
white-noise Welch level = 2σ²/fs; Parseval (FFT, and PSD integral = variance); FIR/Butterworth
pass-band, −3/−6 dB points and stop-band attenuation; zero lag for `filtfilt` and (N−1)/2 lag for
the causal FIR; STFT localisation of a frequency step and one-sided PSD scaling of each frame; ellipse calibration on a synthetic distorted
circle; Kalman bias recovery on synthetic data; CDR decode round-trips and NMEA checksums.

CI (`.github/workflows/ci.yml`, ubuntu-24.04) runs ruff, pytest and an analysis smoke run on
the committed extract.

## Layout

```
imu_spectral/   bag.py (CDR/sqlite reader)  dsp.py (spectra, filters, helpers)
                segments.py (stopped/moving)  yaw.py (complementary + Kalman)
scripts/        extract.py (bags -> data/*.npz)  analyze.py (everything in results/)
data/           compact extract committed for reproducibility
results/        metrics.json, summary.md, extract_report.json, figures/
tests/          pytest suite (synthetic, CPU only, ~2 s)
```

## License

MIT, see [LICENSE](LICENSE).
