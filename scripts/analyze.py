"""Full analysis: spectra, spectrograms, filter design, filtered-vs-raw effects, yaw fusion.

Usage:
    python scripts/analyze.py [--data data] [--out results]

Reads only the committed extract (data/*.npz). Writes results/metrics.json,
results/summary.md and figures under results/figures/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import signal  # noqa: E402

from imu_spectral import dsp  # noqa: E402
from imu_spectral.segments import find_segments, gps_course, gps_speed  # noqa: E402
from imu_spectral.yaw import complementary_yaw, kalman_yaw, mag_heading  # noqa: E402

FS = 40.0
AXES = {"accel": ["ax", "ay", "az"], "gyro": ["gx", "gy", "gz"]}
UNITS = {"accel": "m/s^2", "gyro": "rad/s"}
BANDS = [(0.05, 0.5), (0.5, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 19.5)]
COLORS = {"stopped": "#4C78A8", "driving": "#E45756", "circles": "#54A24B"}

# Filter design parameters (low-pass used for the before/after study).
FC = 2.0  # Hz
FIR_TAPS = 129  # Hamming window method; (N-1)/2 = 64 samples = 1.6 s group delay
BUTTER_ORDER = 4


def r(x, n=4):
    """Round for JSON/markdown output, keeping significant digits for tiny values."""
    x = float(x)
    if x == 0 or not np.isfinite(x):
        return x
    return float(f"{x:.{n}g}")


def load(data_dir: Path):
    d = dict(np.load(data_dir / "drive.npz"))
    c = dict(np.load(data_dir / "circles.npz"))
    for z in (d, c):
        for k in ("gyro", "accel", "mag", "ypr_deg"):
            z[k] = z[k].astype(float)
    return d, c


def concat(x, segs):
    return [x[a:b] for a, b in segs]


# --------------------------------------------------------------------------- spectra


def spectral_study(d, c, stopped, moving, circ_moving, figdir):
    out = {}
    sets = {
        "stopped": (d, stopped),
        "driving": (d, moving),
        "circles": (c, circ_moving),
    }
    for sensor, names in AXES.items():
        fig, axs = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
        for i, name in enumerate(names):
            out[name] = {}
            for label, (z, segs) in sets.items():
                f, p = dsp.welch_psd_segments(concat(z[sensor][:, i], segs), FS, seg_s=10.0)
                floor = np.median(p[(f >= 5) & (f <= 19.5)])
                bands = {
                    f"{lo}-{hi}Hz_rms": r(np.sqrt(dsp.band_power(f, p, lo, hi))) for lo, hi in BANDS
                }
                # Peaks above 0.5 Hz that stand >= 6 dB above their neighbourhood.
                m = f > 0.5
                pk, prop = signal.find_peaks(10 * np.log10(p[m]), prominence=6.0)
                order = np.argsort(prop["prominences"])[::-1][:3]
                peaks = [
                    {"f_hz": r(f[m][pk[j]]), "prominence_db": r(prop["prominences"][j], 3)}
                    for j in order
                ]
                out[name][label] = {
                    "total_rms_0.05-19.5Hz": r(np.sqrt(dsp.band_power(f, p, 0.05, 19.5))),
                    "noise_floor_psd_5-19.5Hz": r(floor),
                    "noise_floor_density_sqrt": r(np.sqrt(floor)),
                    **bands,
                    "prominent_peaks": peaks,
                }
                axs[i].semilogy(f, p, color=COLORS[label], lw=1.1, label=label)
            axs[i].set_ylabel(f"{name} PSD [({UNITS[sensor]})²/Hz]")
            axs[i].grid(True, which="both", alpha=0.3)
        axs[0].legend(loc="upper right")
        axs[-1].set_xlabel("frequency [Hz]  (Nyquist = 20 Hz)")
        fig.suptitle(f"Welch PSD (Hann, 10 s windows, 50% overlap) - {sensor}")
        fig.tight_layout()
        fig.savefig(figdir / f"psd_{sensor}.png", dpi=130)
        plt.close(fig)
    return out


def per_stop_peaks(d, stopped):
    """Strongest spectral peak in 1-19.5 Hz for each stop (Welch, 5 s windows)."""
    out = []
    for a, b in stopped:
        row = {"t_start_s": r(d["t"][a], 5), "t_end_s": r(d["t"][b - 1], 5)}
        for sensor, i, name in [("accel", 0, "ax"), ("accel", 1, "ay"), ("accel", 2, "az")]:
            f, p = dsp.welch_psd(d[sensor][a:b, i], FS, seg_s=5.0)
            m = (f >= 1.0) & (f <= 19.5)
            k = np.argmax(p[m])
            row[name] = {
                "peak_hz": r(f[m][k], 3),
                "peak_over_median_db": r(10 * np.log10(p[m][k] / np.median(p[m])), 3),
            }
        out.append(row)
    return out


def spectrogram_study(d, v_imu, figdir):
    t = d["t"]
    fig = plt.figure(figsize=(11, 10))
    gs = fig.add_gridspec(4, 2, width_ratios=[50, 1], hspace=0.12, wspace=0.03)
    axs = [fig.add_subplot(gs[0, 0])]
    axs += [fig.add_subplot(gs[k, 0], sharex=axs[0]) for k in (1, 2, 3)]
    axs[0].plot(t, v_imu, color="k", lw=0.8)
    axs[0].set_ylabel("GPS speed [m/s]")
    axs[0].grid(alpha=0.3)
    axs[0].set_xlim(t[0], t[-1])
    for a in axs[:-1]:
        a.tick_params(labelbottom=False)
    out = {}
    for row, (ax, (sensor, i, name)) in enumerate(
        zip(axs[1:], [("accel", 2, "az"), ("accel", 0, "ax"), ("gyro", 2, "gz")], strict=True),
        start=1,
    ):
        f, ts, sxx = dsp.stft_spectrogram(d[sensor][:, i], FS, win_s=4.0, hop_s=1.0)
        db = 10 * np.log10(sxx + 1e-20)
        lo, hi = np.percentile(db, [5, 99.5])
        im = ax.pcolormesh(ts, f, db, shading="auto", cmap="viridis", vmin=lo, vmax=hi)
        ax.set_ylabel(f"{name}\nfrequency [Hz]")
        fig.colorbar(im, cax=fig.add_subplot(gs[row, 1]), label="dB")
        # Relation between band power and speed, one value per STFT frame.
        v_frame = np.interp(ts, t, v_imu)
        hf = (f >= 5) & (f <= 19.5)
        mf = (f >= 0.5) & (f < 5)
        p_hf = np.trapezoid(sxx[hf], f[hf], axis=0)
        p_mf = np.trapezoid(sxx[mf], f[mf], axis=0)
        still = v_frame < 0.05
        fast = v_frame > 3.0
        out[name] = {
            "pearson_r_speed_vs_log_power_5-19.5Hz": r(
                np.corrcoef(v_frame, np.log10(p_hf))[0, 1], 3
            ),
            "pearson_r_speed_vs_log_power_0.5-5Hz": r(
                np.corrcoef(v_frame, np.log10(p_mf))[0, 1], 3
            ),
            "median_power_5-19.5Hz_ratio_moving_over_stopped": r(
                np.median(p_hf[fast]) / np.median(p_hf[still]), 3
            ),
            "median_power_0.5-5Hz_ratio_moving_over_stopped": r(
                np.median(p_mf[fast]) / np.median(p_mf[still]), 3
            ),
            "n_frames": int(ts.size),
        }
    axs[-1].set_xlabel("time [s]")
    fig.suptitle("Drive: STFT spectrograms (Hann 4 s window, 1 s hop) with GPS speed", y=0.92)
    fig.savefig(figdir / "spectrogram_drive.png", dpi=130)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- filters


def filter_design(figdir):
    b_fir = dsp.design_fir_lowpass(FC, FS, FIR_TAPS, window="hamming")
    sos = dsp.design_butter_lowpass(FC, FS, BUTTER_ORDER)
    f1, m1, gd1 = dsp.freq_response(b_fir, FS)
    f2, m2, gd2 = dsp.freq_response(sos, FS, sos=True)
    # zero-phase (filtfilt) magnitude is |H|^2 -> doubled in dB
    fig, axs = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    axs[0].plot(f1, m1, label=f"FIR Hamming, {FIR_TAPS} taps (causal)")
    axs[0].plot(f1, 2 * m1, "--", label="FIR, zero-phase filtfilt (|H|²)")
    axs[0].plot(f2, m2, label=f"Butterworth order {BUTTER_ORDER} (causal)")
    axs[0].plot(f2, 2 * m2, "--", label="Butterworth, zero-phase sosfiltfilt (|H|²)")
    axs[0].axvline(FC, color="gray", lw=0.8)
    axs[0].set_ylim(-140, 5)
    axs[0].set_ylabel("magnitude [dB]")
    axs[0].legend(fontsize=8)
    axs[0].grid(alpha=0.3)
    axs[1].plot(f1[f1 < 3], gd1[f1 < 3] / FS, label="FIR (constant)")
    axs[1].plot(f2[f2 < 3], gd2[f2 < 3] / FS, label="Butterworth")
    axs[1].axhline(0, color="k", lw=0.8, label="zero-phase (both)")
    axs[1].set_ylabel("group delay [s]")
    axs[1].set_xlabel("frequency [Hz]")
    axs[1].set_xlim(0, 20)
    axs[1].legend(fontsize=8)
    axs[1].grid(alpha=0.3)
    fig.suptitle(f"Low-pass designs, cutoff {FC} Hz, fs = {FS:.0f} Hz")
    fig.tight_layout()
    fig.savefig(figdir / "filter_response.png", dpi=130)
    plt.close(fig)

    def at(f, m, x):
        return float(np.interp(x, f, m))

    def white_noise_reduction_db(f, m_db):
        """Variance reduction of white noise over 0..fs/2 by the zero-phase filter (|H|^4)."""
        enbw = np.trapezoid(10 ** (4 * m_db / 20), f)
        return 10 * np.log10((FS / 2) / enbw)

    info = {
        "cutoff_hz": FC,
        "fir": {
            "method": "window (Hamming)",
            "taps": FIR_TAPS,
            "kaiser_estimate_taps_for_53dB_1Hz_transition": dsp.fir_numtaps_kaiser(53, 1.0, FS),
            "gain_db_at_fc": r(at(f1, m1, FC), 3),
            "gain_db_at_3hz": r(at(f1, m1, 3.0), 3),
            "max_gain_db_at_or_above_3hz": r(m1[f1 >= 3.0].max(), 3),
            "max_gain_db_at_or_above_5hz": r(m1[f1 >= 5.0].max(), 3),
            "group_delay_s": r(np.median(gd1[f1 < 1.0]) / FS, 4),
            "white_noise_variance_reduction_db_zero_phase": r(white_noise_reduction_db(f1, m1), 3),
        },
        "butterworth": {
            "order": BUTTER_ORDER,
            "gain_db_at_fc": r(at(f2, m2, FC), 3),
            "gain_db_at_5hz": r(at(f2, m2, 5.0), 3),
            "gain_db_at_10hz": r(at(f2, m2, 10.0), 3),
            "group_delay_s_at_0.1hz": r(at(f2, gd2, 0.1) / FS, 4),
            "group_delay_s_at_1hz": r(at(f2, gd2, 1.0) / FS, 4),
            "group_delay_s_peak_passband": r(gd2[f2 <= FC].max() / FS, 4),
            "white_noise_variance_reduction_db_zero_phase": r(white_noise_reduction_db(f2, m2), 3),
        },
    }
    return b_fir, sos, info


def filter_effects(d, stopped, moving, b_fir, sos, v_imu, figdir):
    t = d["t"]
    out = {}
    variants = {
        "fir_zero_phase": lambda x: dsp.apply_fir(b_fir, x, True),
        "fir_causal": lambda x: dsp.apply_fir(b_fir, x, False),
        "butter_zero_phase": lambda x: dsp.apply_sos(sos, x, True),
        "butter_causal": lambda x: dsp.apply_sos(sos, x, False),
    }
    filtered = {k: {s: fn(d[s]) for s in ("accel", "gyro")} for k, fn in variants.items()}

    # 1) noise reduction while stopped (std per axis, skipping 5 s at each end of every run
    #    so causal start-up / filtfilt edge effects do not count)
    #    Each stop's own mean is removed first: the mean differs from stop to stop (gravity
    #    leaks into x/y when the car stands on a slope), which is not noise.
    trim = int(5 * FS)
    spans = [(a + trim, b - trim) for a, b in stopped if b - a > 2 * trim]
    idx = np.concatenate([np.arange(a, b) for a, b in spans])

    def pooled_std(x):
        return np.sqrt(np.mean(np.concatenate([(x[a:b] - x[a:b].mean()) ** 2 for a, b in spans])))

    nr = {}
    for sensor, names in AXES.items():
        for i, name in enumerate(names):
            raw_sd = pooled_std(d[sensor][:, i])
            row = {"raw_std": r(raw_sd)}
            for k in ("fir_zero_phase", "butter_zero_phase"):
                sd = pooled_std(filtered[k][sensor][:, i])
                row[f"{k}_std"] = r(sd)
                row[f"{k}_variance_reduction_db"] = r(20 * np.log10(raw_sd / sd), 3)
            nr[name] = row
    out["stopped_noise_reduction"] = nr
    out["stopped_samples_used"] = int(idx.size)

    # 2) how much of the moving-signal variance survives the 2 Hz low-pass
    midx = np.concatenate([np.arange(a, b) for a, b in moving])
    kept = {}
    for sensor, names in AXES.items():
        for i, name in enumerate(names):
            x = d[sensor][midx, i] - d[sensor][midx, i].mean()
            y = filtered["butter_zero_phase"][sensor][midx, i]
            y = y - y.mean()
            kept[name] = r(np.var(y) / np.var(x), 3)
    out["moving_variance_fraction_kept_butter_zero_phase"] = kept

    # 3) measured lag of causal outputs vs zero-phase outputs (yaw rate while moving)
    #    Both outputs are band-passed 0.2-1.5 Hz (zero-phase, so no extra lag) first: the
    #    yaw rate is dominated by slow turns whose broad correlation peak hides the delay.
    bp = signal.butter(2, [0.2, 1.5], btype="band", fs=FS, output="sos")
    lag = {}
    for fam in ("fir", "butter"):
        zp = signal.sosfiltfilt(bp, filtered[f"{fam}_zero_phase"]["gyro"][:, 2])
        ca = signal.sosfiltfilt(bp, filtered[f"{fam}_causal"]["gyro"][:, 2])
        lag[fam] = r(dsp.estimate_lag_s(zp[midx], ca[midx], FS), 4)
    out["measured_lag_causal_vs_zero_phase_s_gz"] = lag

    # 4) derived quantity: lateral acceleration vs yaw-rate x GPS speed (centripetal model)
    ref = d["gyro"][:, 2] * v_imu
    lat = {}
    for k in ["raw", *variants]:
        ay = d["accel"][:, 1] if k == "raw" else filtered[k]["accel"][:, 1]
        x, y = ref[midx], ay[midx]
        A = np.column_stack([x, np.ones_like(x)])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - A @ coef
        lat[k] = {
            "gain": r(coef[0], 4),
            "pearson_r": r(np.corrcoef(x, y)[0, 1], 4),
            "residual_rms_m_s2": r(np.std(resid), 4),
            "snr_db": r(10 * np.log10(np.var(A @ coef) / np.var(resid)), 3),
        }
    out["lateral_accel_vs_yawrate_times_speed"] = lat

    # figure: before/after in time (moving) and in frequency (stopped)
    a0 = moving[int(np.argmax([b - a for a, b in moving]))][0]
    sl = slice(a0, a0 + int(30 * FS))
    fig, axs = plt.subplots(2, 1, figsize=(10, 7))
    axs[0].plot(t[sl], d["accel"][sl, 1], color="0.7", lw=0.7, label="raw ay")
    axs[0].plot(t[sl], filtered["fir_causal"]["accel"][sl, 1], label="FIR causal")
    axs[0].plot(t[sl], filtered["butter_causal"]["accel"][sl, 1], label="Butterworth causal")
    axs[0].plot(
        t[sl],
        filtered["butter_zero_phase"]["accel"][sl, 1],
        "k",
        lw=1.3,
        label="Butterworth zero-phase",
    )
    g = lat["butter_zero_phase"]["gain"]
    axs[0].plot(t[sl], g * ref[sl], ":", color="m", lw=1.3, label=f"{g:.2f}·gz·v_gps")
    axs[0].set_xlabel("time [s]")
    axs[0].set_ylabel("lateral accel [m/s²]")
    axs[0].legend(fontsize=8, ncol=3)
    axs[0].grid(alpha=0.3)
    segs = concat(d["accel"][:, 2], stopped)
    f, p = dsp.welch_psd_segments(segs, FS)
    axs[1].semilogy(f, p, color="0.5", label="raw az (stopped)")
    for k in ("fir_zero_phase", "butter_zero_phase"):
        f, p = dsp.welch_psd_segments(concat(filtered[k]["accel"][:, 2], stopped), FS)
        axs[1].semilogy(f, np.maximum(p, 1e-14), label=k)
    axs[1].set_xlabel("frequency [Hz]")
    axs[1].set_ylabel("PSD [(m/s²)²/Hz]")
    axs[1].legend(fontsize=8)
    axs[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(figdir / "filter_before_after.png", dpi=130)
    plt.close(fig)
    return out, filtered


# --------------------------------------------------------------------------- velocity


def velocity_study(d, stopped, filtered, v_t, v_gps, figdir):
    """Forward velocity from integrating x-acceleration, compared with GPS speed.

    Every variant starts at rest at the beginning of the first detected stop, so the
    comparison window is identical for all of them.
    """
    t = d["t"]
    s0 = stopped[0][0]
    tt = t[s0:]
    ax_raw = d["accel"][s0:, 0]
    ax_lp = filtered["butter_zero_phase"]["accel"][s0:, 0]
    stops = [(a - s0, b - s0) for a, b in sorted(stopped)]
    first = slice(*stops[0])

    def zupt(ax):
        """Bias re-estimated at every stop; velocity held at 0 while stopped and the
        integration drift between two stops removed linearly (uses the stop times)."""
        v = np.zeros_like(ax)
        bias = np.mean(ax[first])
        prev_end = stops[0][1]
        for a, b in stops[1:] + [(len(ax), len(ax))]:
            seg = slice(prev_end, a)
            vi = dsp.integrate(tt[seg], ax[seg] - bias)
            if a < len(ax) and vi.size > 1:
                vi = vi - np.linspace(0, vi[-1], vi.size)  # must be at rest when next stop begins
            v[seg] = vi
            if a < len(ax):
                bias = np.mean(ax[a:b])
                prev_end = b
        return v

    cases = {
        "raw_integration": dsp.integrate(tt, ax_raw),
        "bias_from_first_stop": dsp.integrate(tt, ax_raw - ax_raw[first].mean()),
        "bias_from_first_stop_plus_lowpass": dsp.integrate(tt, ax_lp - ax_lp[first].mean()),
        "zupt_raw": zupt(ax_raw),
        "zupt_lowpass": zupt(ax_lp),
    }
    per_stop = [ax_raw[a:b].mean() for a, b in stops]
    ev = v_t >= tt[0]
    out = {
        "window_start_s": r(tt[0], 5),
        "window_s": r(tt[-1] - tt[0], 5),
        "mean_ax_while_stopped_m_s2": r(np.mean(per_stop), 4),
        "std_of_per_stop_mean_ax_m_s2": r(np.std(per_stop), 4),
        "min_max_per_stop_mean_ax_m_s2": [r(min(per_stop), 4), r(max(per_stop), 4)],
    }
    fig, axp = plt.subplots(figsize=(11, 4.5))
    axp.plot(v_t[ev], v_gps[ev], "k", lw=1.5, label="GPS speed")
    for k, v in cases.items():
        vg = np.interp(v_t[ev], tt, v)
        out[k] = {
            "rmse_vs_gps_m_s": r(np.sqrt(np.mean((vg - v_gps[ev]) ** 2)), 4),
            "final_value_m_s": r(v[-1], 4),
        }
        axp.plot(tt, v, lw=0.9, label=k)
    out["max_abs_diff_zupt_raw_vs_zupt_lowpass_m_s"] = r(
        np.max(np.abs(cases["zupt_raw"] - cases["zupt_lowpass"])), 4
    )
    axp.set_ylim(-15, 25)
    axp.set_xlabel("time [s]")
    axp.set_ylabel("forward velocity [m/s]")
    axp.legend(fontsize=8, ncol=3)
    axp.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figdir / "velocity.png", dpi=130)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- yaw


def mag_calibration(c, d, figdir):
    circ = c["gps_t"]
    moving_t = circ[1:][np.hypot(np.diff(c["gps_east"]), np.diff(c["gps_north"])) > 2.5]
    m = (c["t"] >= moving_t.min()) & (c["t"] <= moving_t.max())
    mx, my = c["mag"][m, 0], c["mag"][m, 1]
    center, M = dsp.fit_ellipse_calibration(mx, my)
    cal = (M @ (np.column_stack([mx, my]) - center).T).T
    rad = np.hypot(*cal.T)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot(mx * 1e6, my * 1e6, ".", ms=1.5, color="0.6", label="raw (circles)")
    ax.plot(cal[:, 0] * 1e6, cal[:, 1] * 1e6, ".", ms=1.5, label="hard+soft-iron corrected")
    ax.set_aspect("equal")
    ax.set_xlabel("mag x [µT]")
    ax.set_ylabel("mag y [µT]")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figdir / "mag_calibration.png", dpi=130)
    plt.close(fig)
    dcal = (M @ (d["mag"][:, :2] - center).T).T
    dr = np.hypot(*dcal.T)
    info = {
        "hard_iron_center_uT": [r(v * 1e6) for v in center],
        "soft_iron_matrix": [[r(v) for v in row] for row in M],
        "circles_corrected_radius_cv": r(rad.std() / rad.mean(), 3),
        "circles_raw_radius_cv_about_mean": r(
            np.hypot(mx - mx.mean(), my - my.mean()).std()
            / np.hypot(mx - mx.mean(), my - my.mean()).mean(),
            3,
        ),
        "drive_corrected_radius_cv": r(dr.std() / dr.mean(), 3),
        "circles_samples_used": int(m.sum()),
    }
    return center, M, dcal, info


def circ_offset_rms(est, ref):
    """RMS wrapped error after removing the circular-mean constant offset (rad)."""
    e = dsp.wrap_pi(est - ref)
    off = np.angle(np.mean(np.exp(1j * e)))
    return float(np.sqrt(np.mean(dsp.wrap_pi(e - off) ** 2))), float(off)


def yaw_study(d, stopped, dcal, b_fir, sos, figdir):
    t = d["t"]
    gz = d["gyro"][:, 2]
    yaw_mag = mag_heading(dcal[:, 0], dcal[:, 1])
    yaw_mag_lp = np.angle(dsp.apply_sos(sos, np.exp(1j * yaw_mag), True))
    first = slice(*stopped[0])
    bias0 = gz[first].mean()
    yaw_gyro = dsp.wrap_pi(dsp.integrate(t, gz - bias0, yaw_mag_lp[0]))
    yaw_gyro_lp = dsp.wrap_pi(dsp.integrate(t, dsp.apply_sos(sos, gz, True) - bias0, yaw_mag_lp[0]))
    yaw_vn = np.deg2rad(d["ypr_deg"][:, 0])

    # noise numbers while stopped (per stop: std about the stop's own mean)
    trim = int(5 * FS)

    def stop_std(y):
        vals = []
        for a, b in stopped:
            if b - a > 2 * trim:
                e = y[a + trim : b - trim]
                e = dsp.wrap_pi(e - np.angle(np.mean(np.exp(1j * e))))
                vals.append(np.var(e))
        return float(np.sqrt(np.mean(vals)))

    f, p = dsp.welch_psd_segments(concat(gz, stopped), FS)
    gyro_psd_floor = float(np.median(p[(f >= 5) & (f <= 19.5)]))
    meas_var_stopped = stop_std(yaw_mag) ** 2

    # GPS course reference when moving fast enough for the course to be meaningful
    ct, course = gps_course(d["gps_t"], d["gps_east"], d["gps_north"])
    vt, v = gps_speed(d["gps_t"], d["gps_east"], d["gps_north"])
    use = v > 3.0

    def at_gps(y):
        return np.angle(np.interp(ct[use], t, np.cos(y)) + 1j * np.interp(ct[use], t, np.sin(y)))

    est = {
        "gyro_integration_raw": yaw_gyro,
        "gyro_integration_lowpassed_rate": yaw_gyro_lp,
        "magnetometer_raw": yaw_mag,
        "magnetometer_lowpass_2hz": yaw_mag_lp,
        "vn100_onboard_yaw": yaw_vn,
    }
    for tau in (1.6, 10.0, 50.0):
        est[f"complementary_tau{tau:g}s"] = complementary_yaw(t, gz - bias0, yaw_mag, tau)
    kf_cases = {
        "kalman_R_stopped": meas_var_stopped,
        "kalman_R_5deg": np.deg2rad(5.0) ** 2,
        "kalman_R_20deg": np.deg2rad(20.0) ** 2,
    }
    q_gyro = gyro_psd_floor / 2.0  # one-sided PSD -> continuous white-noise intensity
    q_bias = 1e-8
    kf_bias = {}
    kf_runs = [(k, R, q_bias) for k, R in kf_cases.items()]
    kf_runs.append(("kalman_R_5deg_qbias_1e-12", np.deg2rad(5.0) ** 2, 1e-12))
    for k, R, qb in kf_runs:
        y, b, _ = kalman_yaw(t, gz, yaw_mag, q_gyro, qb, R, bias0=bias0)
        est[k] = y
        kf_bias[k] = b
    res = {}
    for k, y in est.items():
        rms, off = circ_offset_rms(at_gps(y), course[use])
        res[k] = {
            "rms_deg_vs_gps_course": r(np.rad2deg(rms), 3),
            "offset_deg": r(np.rad2deg(off), 3),
        }
    out = {
        "gps_course_samples_used": int(use.sum()),
        "gyro_bias_first_stop_rad_s": r(bias0, 4),
        "gyro_z_psd_floor_stopped": r(gyro_psd_floor),
        "kalman_q_gyro": r(q_gyro),
        "kalman_q_bias": q_bias,
        "kalman_R_stopped_deg": r(np.rad2deg(np.sqrt(meas_var_stopped)), 3),
        "mag_yaw_std_stopped_deg_raw": r(np.rad2deg(stop_std(yaw_mag)), 3),
        "mag_yaw_std_stopped_deg_lowpass": r(np.rad2deg(stop_std(yaw_mag_lp)), 3),
        "gyro_yaw_max_abs_diff_raw_vs_lowpassed_rate_deg": r(
            np.rad2deg(np.max(np.abs(dsp.wrap_pi(yaw_gyro - yaw_gyro_lp)))), 3
        ),
        "kalman_final_bias_rad_s": {k: r(b[-1], 4) for k, b in kf_bias.items()},
        "kalman_bias_range_after_60s_rad_s": {
            k: [r(b[t > 60].min(), 3), r(b[t > 60].max(), 3)] for k, b in kf_bias.items()
        },
        "gz_mean_per_stop_rad_s": [r(gz[a:b].mean(), 3) for a, b in stopped],
        "estimators": res,
    }

    fig, axs = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    show = [
        "magnetometer_raw",
        "gyro_integration_raw",
        "complementary_tau10s",
        "kalman_R_5deg",
        "vn100_onboard_yaw",
    ]
    axs[0].plot(ct[use], np.rad2deg(course[use]), "k.", ms=3, label="GPS course (v>3 m/s)")
    for k in show:
        off = res[k]["offset_deg"]
        yd = np.rad2deg(dsp.wrap_pi(est[k] - np.deg2rad(off)))
        yd[1:][np.abs(np.diff(yd)) > 180] = np.nan  # break the line at +/-180 wraps
        axs[0].plot(t, yd, lw=0.8, label=f"{k} (offset {off:.0f}°)")
    axs[0].set_ylabel("heading [deg]")
    axs[0].legend(fontsize=7, ncol=2)
    axs[0].grid(alpha=0.3)
    for k, b in kf_bias.items():
        axs[1].plot(t, b, lw=0.9, label=k)
    axs[1].axhline(bias0, color="k", ls=":", label="mean gz at first stop")
    axs[1].set_ylabel("KF gyro bias [rad/s]")
    axs[1].set_xlabel("time [s]")
    axs[1].legend(fontsize=7)
    axs[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figdir / "yaw_estimators.png", dpi=130)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- report


def timing_figure(d, figdir):
    dt = np.diff(d["t"]) * 1e3
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(dt, bins=120, color="#4C78A8")
    ax.set_yscale("log")
    ax.set_xlabel("IMU sample interval [ms] (header stamps)")
    ax.set_ylabel("count")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figdir / "timing_hist.png", dpi=130)
    plt.close(fig)


def write_summary(m: dict, path: Path):
    L = ["# Summary (auto-generated by scripts/analyze.py)", ""]
    s = m["segments"]
    L += [
        f"Segments: {s['n_stopped']} stopped runs ({s['stopped_s']} s), "
        f"{s['n_moving']} moving runs ({s['moving_s']} s), circles moving {s['circles_s']} s.",
        "",
    ]
    L += [
        "## Spectra (Welch, 10 s Hann windows)",
        "",
        "| axis | set | RMS 0.05-19.5 Hz | floor PSD 5-19.5 Hz | sqrt(floor) | "
        "RMS 0.5-2 | RMS 2-5 | RMS 5-10 | RMS 10-19.5 | top peaks (Hz) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for ax, sets in m["spectra"].items():
        for lab, v in sets.items():
            pk = ", ".join(f"{p['f_hz']} ({p['prominence_db']} dB)" for p in v["prominent_peaks"])
            L.append(
                f"| {ax} | {lab} | {v['total_rms_0.05-19.5Hz']} | "
                f"{v['noise_floor_psd_5-19.5Hz']} | {v['noise_floor_density_sqrt']} | "
                f"{v['0.5-2.0Hz_rms']} | {v['2.0-5.0Hz_rms']} | {v['5.0-10.0Hz_rms']} | "
                f"{v['10.0-19.5Hz_rms']} | {pk or '-'} |"
            )
    L += [
        "",
        "## Spectrogram band power vs speed",
        "",
        "```",
        json.dumps(m["spectrogram"], indent=2),
        "```",
        "",
    ]
    L += [
        "## Strongest 1-19.5 Hz peak in each stop (accel)",
        "",
        "| stop [s] | ax Hz (dB over median) | ay Hz | az Hz |",
        "|---|---|---|---|",
    ]
    for row in m["per_stop_peaks"]:
        cells = [
            f"{row[k]['peak_hz']} ({row[k]['peak_over_median_db']})" for k in ("ax", "ay", "az")
        ]
        L.append(f"| {row['t_start_s']}-{row['t_end_s']} | " + " | ".join(cells) + " |")
    L += [""]
    L += ["## Filters", "", "```", json.dumps(m["filters"], indent=2), "```", ""]
    L += ["## Filter effects", "", "```", json.dumps(m["filter_effects"], indent=2), "```", ""]
    L += ["## Velocity", "", "```", json.dumps(m["velocity"], indent=2), "```", ""]
    L += [
        "## Magnetometer calibration",
        "",
        "```",
        json.dumps(m["mag_calibration"], indent=2),
        "```",
        "",
    ]
    L += ["## Yaw", "", "```", json.dumps(m["yaw"], indent=2), "```", ""]
    path.write_text("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=Path("data"), type=Path)
    ap.add_argument("--out", default=Path("results"), type=Path)
    args = ap.parse_args()
    figdir = args.out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    d, c = load(args.data)
    vt, v = gps_speed(d["gps_t"], d["gps_east"], d["gps_north"])
    v_imu = np.interp(d["t"], vt, v)
    stopped, moving = find_segments(
        d["t"], d["gyro"][:, 2], v_imu, FS, stop_speed=0.3, stop_gyro_std=0.005
    )
    cvt, cv = gps_speed(c["gps_t"], c["gps_east"], c["gps_north"])
    _, circ_moving = find_segments(
        c["t"], c["gyro"][:, 2], np.interp(c["t"], cvt, cv), FS, move_speed=2.5
    )

    m = {
        "segments": {
            "n_stopped": len(stopped),
            "stopped_s": r(sum(b - a for a, b in stopped) / FS, 4),
            "n_moving": len(moving),
            "moving_s": r(sum(b - a for a, b in moving) / FS, 4),
            "circles_s": r(sum(b - a for a, b in circ_moving) / FS, 4),
            "stopped_runs_s": [[r(d["t"][a], 5), r(d["t"][b - 1], 5)] for a, b in stopped],
            "moving_runs_s": [[r(d["t"][a], 5), r(d["t"][b - 1], 5)] for a, b in moving],
            "gps_speed_max_m_s": r(v.max(), 3),
        }
    }
    timing_figure(d, figdir)
    m["spectra"] = spectral_study(d, c, stopped, moving, circ_moving, figdir)
    m["spectrogram"] = spectrogram_study(d, v_imu, figdir)
    m["per_stop_peaks"] = per_stop_peaks(d, stopped)
    b_fir, sos, m["filters"] = filter_design(figdir)
    m["filter_effects"], filtered = filter_effects(d, stopped, moving, b_fir, sos, v_imu, figdir)
    m["velocity"] = velocity_study(d, stopped, filtered, vt, v, figdir)
    _, _, dcal, m["mag_calibration"] = mag_calibration(c, d, figdir)
    m["yaw"] = yaw_study(d, stopped, dcal, b_fir, sos, figdir)

    (args.out / "metrics.json").write_text(json.dumps(m, indent=2))
    write_summary(m, args.out / "summary.md")
    print(json.dumps(m, indent=1)[:200000])


if __name__ == "__main__":
    main()
