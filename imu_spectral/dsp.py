"""Signal-processing helpers used by the analysis scripts and validated in tests/."""

from __future__ import annotations

import warnings

import numpy as np
from scipy import signal
from scipy.integrate import cumulative_trapezoid

# --------------------------------------------------------------------------- timing


def timing_stats(t: np.ndarray, nominal_hz: float) -> dict:
    """Sample-interval statistics for a timestamp vector (seconds)."""
    t = np.asarray(t, dtype=float)
    dt = np.diff(t)
    nominal_dt = 1.0 / nominal_hz
    thr = 1.5 * nominal_dt
    gaps = dt > thr
    return {
        "n": int(t.size),
        "duration_s": float(t[-1] - t[0]),
        "mean_rate_hz": float((t.size - 1) / (t[-1] - t[0])),
        "median_dt_s": float(np.median(dt)),
        "std_dt_s": float(np.std(dt)),
        "min_dt_s": float(dt.min()),
        "max_dt_s": float(dt.max()),
        "p99_abs_jitter_s": float(np.percentile(np.abs(dt - nominal_dt), 99)),
        "gap_threshold_s": thr,
        "n_gaps": int(gaps.sum()),
        "time_in_gaps_s": float(np.sum(dt[gaps] - nominal_dt)),
        "n_nonpositive_dt": int(np.sum(dt <= 0)),
    }


def resample_uniform(t: np.ndarray, x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate ``x`` (N, ...) onto a uniform grid at ``fs`` covering ``t``."""
    tu = np.arange(t[0], t[-1], 1.0 / fs)
    x = np.asarray(x)
    if x.ndim == 1:
        return tu, np.interp(tu, t, x)
    return tu, np.column_stack([np.interp(tu, t, x[:, k]) for k in range(x.shape[1])])


# --------------------------------------------------------------------------- spectra


def amplitude_spectrum(x: np.ndarray, fs: float, window: str = "hann"):
    """Single-sided amplitude spectrum, corrected for the window's coherent gain.

    A sinusoid ``A sin(2 pi f t)`` that falls on a bin gives a peak of height ``A``.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    w = signal.get_window(window, n, fftbins=True)
    X = np.fft.rfft((x - x.mean()) * w)
    amp = np.abs(X) / w.sum()
    amp[1:] *= 2.0
    if n % 2 == 0:
        amp[-1] /= 2.0
    f = np.fft.rfftfreq(n, 1.0 / fs)
    return f, amp


def welch_psd(x: np.ndarray, fs: float, seg_s: float = 10.0, overlap: float = 0.5):
    """One-sided Welch PSD (Hann window, mean removed per segment), units^2/Hz."""
    x = np.asarray(x, dtype=float)
    nper = min(int(round(seg_s * fs)), x.size)
    return signal.welch(
        x,
        fs=fs,
        window="hann",
        nperseg=nper,
        noverlap=int(nper * overlap),
        detrend="constant",
        scaling="density",
    )


def welch_psd_segments(segments: list[np.ndarray], fs: float, seg_s: float = 10.0):
    """Average Welch PSDs of several separate segments, weighted by number of windows."""
    nper = int(round(seg_s * fs))
    acc, weight, f = None, 0.0, None
    for x in segments:
        if x.size < nper:
            continue
        f, p = welch_psd(x, fs, seg_s)
        nwin = 1 + (x.size - nper) // (nper // 2)
        acc = p * nwin if acc is None else acc + p * nwin
        weight += nwin
    if acc is None:
        raise ValueError("no segment long enough for the requested Welch window")
    return f, acc / weight


def band_power(f: np.ndarray, pxx: np.ndarray, lo: float, hi: float) -> float:
    """Integrate a PSD over [lo, hi] Hz (trapezoid) -> variance contributed by that band."""
    m = (f >= lo) & (f <= hi)
    return float(np.trapezoid(pxx[m], f[m]))


def stft_spectrogram(x: np.ndarray, fs: float, win_s: float = 4.0, hop_s: float = 1.0):
    """One-sided PSD per frame (units^2/Hz) from a Hann-window STFT. Returns f, t, Sxx.

    ``fft_mode="onesided2X"`` doubles the non-DC/Nyquist bins so that integrating a frame over
    frequency gives that frame's variance, the same convention as :func:`welch_psd`.
    """
    nper = int(round(win_s * fs))
    hop = int(round(hop_s * fs))
    sft = signal.ShortTimeFFT(
        signal.windows.hann(nper, sym=False), hop, fs, fft_mode="onesided2X", scale_to="psd"
    )
    sxx = sft.spectrogram(np.asarray(x, dtype=float) - np.mean(x), detr="constant")
    t = sft.t(len(x))
    keep = (t >= 0) & (t <= (len(x) - 1) / fs)
    return sft.f, t[keep], sxx[:, keep]


# --------------------------------------------------------------------------- filters


def design_fir_lowpass(fc: float, fs: float, numtaps: int, window: str = "hamming"):
    """Linear-phase FIR low-pass by the window method (odd ``numtaps`` -> type I)."""
    if numtaps % 2 == 0:
        raise ValueError("use an odd number of taps for a type-I linear-phase low-pass")
    return signal.firwin(numtaps, fc, window=window, fs=fs)


def fir_numtaps_kaiser(ripple_db: float, transition_hz: float, fs: float) -> int:
    """Kaiser-formula estimate of taps for a given stop-band attenuation and transition width."""
    n, _ = signal.kaiserord(ripple_db, transition_hz / (0.5 * fs))
    return n + 1 if n % 2 == 0 else n


def design_butter_lowpass(fc: float, fs: float, order: int = 4):
    """Butterworth low-pass as second-order sections."""
    return signal.butter(order, fc, btype="low", fs=fs, output="sos")


def apply_fir(b: np.ndarray, x: np.ndarray, zero_phase: bool) -> np.ndarray:
    if zero_phase:
        return signal.filtfilt(b, [1.0], x, axis=0)
    return signal.lfilter(b, [1.0], x, axis=0)


def apply_sos(sos: np.ndarray, x: np.ndarray, zero_phase: bool) -> np.ndarray:
    if zero_phase:
        return signal.sosfiltfilt(sos, x, axis=0)
    return signal.sosfilt(sos, x, axis=0)


def freq_response(b_or_sos, fs: float, sos: bool = False, n: int = 4096):
    """Frequency (Hz), magnitude (dB) and group delay (samples) of a filter."""
    if sos:
        f, h = signal.sosfreqz(b_or_sos, worN=n, fs=fs)
        b, a = signal.sos2tf(b_or_sos)
    else:
        f, h = signal.freqz(b_or_sos, worN=n, fs=fs)
        b, a = b_or_sos, [1.0]
    with warnings.catch_warnings():
        # IIR group delay is ill-conditioned near Nyquist where |H| ~ 0; values there are unused
        warnings.simplefilter("ignore", UserWarning)
        _, gd = signal.group_delay((b, a), w=n, fs=fs)
    mag_db = 20 * np.log10(np.maximum(np.abs(h), 1e-12))
    return f, mag_db, gd


def estimate_lag_s(reference: np.ndarray, delayed: np.ndarray, fs: float, max_lag_s: float = 5.0):
    """Lag (s) maximising the cross-correlation; positive = ``delayed`` lags ``reference``."""
    a = np.asarray(reference, float) - np.mean(reference)
    b = np.asarray(delayed, float) - np.mean(delayed)
    corr = signal.correlate(b, a, mode="full")
    lags = signal.correlation_lags(b.size, a.size, mode="full")
    m = np.abs(lags) <= int(max_lag_s * fs)
    k = np.argmax(corr[m])
    return float(lags[m][k] / fs)


# --------------------------------------------------------------------------- misc


def wrap_pi(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def integrate(t: np.ndarray, x: np.ndarray, initial: float = 0.0) -> np.ndarray:
    return cumulative_trapezoid(x, t, initial=0.0) + initial


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return [start, stop) index pairs of consecutive True runs."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(int))
    starts = np.flatnonzero(d == 1)
    stops = np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), stops.tolist(), strict=True))


def fit_ellipse_calibration(mx: np.ndarray, my: np.ndarray):
    """Hard/soft-iron calibration in the horizontal plane from a least-squares ellipse fit.

    Fits ``A x^2 + B x y + C y^2 + D x + E y = 1`` and returns ``(center, M)`` such that
    ``M @ (p - center)`` lies on a circle of radius equal to the ellipse's mean semi-axis.
    """
    x = np.asarray(mx, float)
    y = np.asarray(my, float)
    s = np.std(np.concatenate([x, y]))  # scale for conditioning
    xs, ys = x / s, y / s
    D = np.column_stack([xs**2, xs * ys, ys**2, xs, ys])
    A, B, C, Dc, E = np.linalg.lstsq(D, np.ones_like(xs), rcond=None)[0]
    Q = np.array([[A, B / 2], [B / 2, C]])
    center = -0.5 * np.linalg.solve(Q, np.array([Dc, E]))
    k = 1.0 + center @ Q @ center  # (p-c)^T Q (p-c) = k
    evals, evecs = np.linalg.eigh(Q / k)
    if np.any(evals <= 0):
        raise ValueError("fit is not an ellipse")
    semi = 1.0 / np.sqrt(evals)
    r = semi.mean()
    M = evecs @ np.diag(np.sqrt(evals) * r) @ evecs.T
    return center * s, M
