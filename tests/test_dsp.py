"""DSP checks on synthetic signals with known answers."""

import numpy as np
import pytest

from imu_spectral import dsp

FS = 40.0


def test_amplitude_spectrum_recovers_sine_amplitude():
    t = np.arange(4000) / FS  # 100 s -> 0.01 Hz bins; 3.0 Hz sits exactly on a bin
    x = 0.7 * np.sin(2 * np.pi * 3.0 * t) + 0.2
    f, amp = dsp.amplitude_spectrum(x, FS)
    k = np.argmax(amp)
    assert f[k] == pytest.approx(3.0)
    assert amp[k] == pytest.approx(0.7, rel=1e-3)


def test_welch_white_noise_level_matches_theory():
    rng = np.random.default_rng(0)
    sigma = 0.05
    x = rng.normal(0, sigma, 400_000)
    f, p = dsp.welch_psd(x, FS, seg_s=10.0)
    expected = 2 * sigma**2 / FS  # one-sided density of white noise
    assert np.median(p[1:-1]) == pytest.approx(expected, rel=0.03)


def test_welch_band_power_equals_variance_parseval():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1.0, 200_000) + 0.5 * np.sin(2 * np.pi * 7.3 * np.arange(200_000) / FS)
    f, p = dsp.welch_psd(x, FS, seg_s=10.0)
    assert dsp.band_power(f, p, 0, FS / 2) == pytest.approx(np.var(x), rel=0.02)


def test_parseval_discrete_fft():
    rng = np.random.default_rng(2)
    x = rng.normal(size=1024)
    X = np.fft.fft(x)
    assert np.sum(x**2) == pytest.approx(np.sum(np.abs(X) ** 2) / x.size, rel=1e-12)


def test_sine_power_in_psd_band():
    t = np.arange(40_000) / FS
    a = 0.3
    x = a * np.sin(2 * np.pi * 5.0 * t)
    f, p = dsp.welch_psd(x, FS, seg_s=10.0)
    assert dsp.band_power(f, p, 4.5, 5.5) == pytest.approx(a**2 / 2, rel=0.01)


def test_welch_segments_average_matches_single_record():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, 40_000)
    _, p_one = dsp.welch_psd(x, FS)
    _, p_seg = dsp.welch_psd_segments([x[:20_000], x[20_000:]], FS)
    assert np.median(p_seg / p_one) == pytest.approx(1.0, rel=0.05)
    with pytest.raises(ValueError):
        dsp.welch_psd_segments([x[:10]], FS)


def test_fir_lowpass_stopband_and_passband():
    b = dsp.design_fir_lowpass(2.0, FS, 129, "hamming")
    f, mag_db, gd = dsp.freq_response(b, FS)
    assert np.max(np.abs(mag_db[f <= 1.0])) < 0.1  # flat pass band
    assert mag_db[np.argmin(np.abs(f - 2.0))] == pytest.approx(-6.0, abs=0.2)  # window method
    assert mag_db[f >= 3.0].max() < -50  # Hamming side lobes ~ -53 dB
    assert np.allclose(gd[f < 1.5], 64, atol=1e-6)  # (N-1)/2 samples
    with pytest.raises(ValueError):
        dsp.design_fir_lowpass(2.0, FS, 128)


def test_butterworth_minus3db_at_cutoff_and_rolloff():
    sos = dsp.design_butter_lowpass(2.0, FS, 4)
    f, mag_db, _ = dsp.freq_response(sos, FS, sos=True, n=8192)
    assert np.interp(2.0, f, mag_db) == pytest.approx(-3.01, abs=0.05)
    # 4th order: ~ -24 dB/octave well above cutoff (bilinear warping makes it steeper)
    assert np.interp(8.0, f, mag_db) < np.interp(4.0, f, mag_db) - 23


def test_filter_attenuates_stopband_sine_in_time_domain():
    t = np.arange(8000) / FS
    low = np.sin(2 * np.pi * 0.5 * t)
    high = np.sin(2 * np.pi * 8.0 * t)
    sos = dsp.design_butter_lowpass(2.0, FS, 4)
    y = dsp.apply_sos(sos, low + high, zero_phase=True)
    inner = slice(400, -400)
    assert np.std(y[inner] - low[inner]) < 0.01


def test_zero_phase_has_no_lag_causal_fir_lags_half_length():
    t = np.arange(8000) / FS
    rng = np.random.default_rng(4)
    x = (
        np.sin(2 * np.pi * 0.4 * t)
        + 0.5 * np.sin(2 * np.pi * 1.1 * t)
        + 0.1 * rng.normal(size=t.size)
    )
    b = dsp.design_fir_lowpass(2.0, FS, 129)
    y_zp = dsp.apply_fir(b, x, zero_phase=True)
    y_c = dsp.apply_fir(b, x, zero_phase=False)
    assert dsp.estimate_lag_s(x, y_zp, FS) == pytest.approx(0.0, abs=1 / FS)
    assert dsp.estimate_lag_s(x, y_c, FS) == pytest.approx(64 / FS, abs=1 / FS)


def test_estimate_lag_sign():
    rng = np.random.default_rng(5)
    x = rng.normal(size=4000)
    y = np.roll(x, 10)
    assert dsp.estimate_lag_s(x, y, FS) == pytest.approx(10 / FS)


def test_kaiser_tap_estimate_is_odd_and_reasonable():
    n = dsp.fir_numtaps_kaiser(53, 1.0, FS)
    assert n % 2 == 1
    assert 100 < n < 160


def test_timing_stats_detects_gap():
    t = np.arange(0, 10, 1 / FS)
    t = np.delete(t, np.arange(100, 105))  # remove 5 samples -> one 150 ms gap
    st = dsp.timing_stats(t, 40.0)
    assert st["n_gaps"] == 1
    assert st["max_dt_s"] == pytest.approx(0.15)
    assert st["time_in_gaps_s"] == pytest.approx(0.125)


def test_resample_uniform_linear_signal_exact():
    t = np.sort(np.random.default_rng(6).uniform(0, 10, 500))
    tu, xu = dsp.resample_uniform(t, 3 * t + 1, FS)
    assert np.allclose(xu, 3 * tu + 1)


def test_stft_locates_chirp_segments():
    t = np.arange(int(60 * FS)) / FS
    x = np.where(t < 30, np.sin(2 * np.pi * 3 * t), np.sin(2 * np.pi * 12 * t))
    f, ts, s = dsp.stft_spectrogram(x, FS, win_s=4.0, hop_s=1.0)
    peak_f = f[np.argmax(s, axis=0)]
    assert np.all(peak_f[(ts > 5) & (ts < 25)] == pytest.approx(3.0, abs=0.25))
    assert np.all(peak_f[(ts > 35) & (ts < 55)] == pytest.approx(12.0, abs=0.25))


def test_stft_frames_are_one_sided_psd():
    rng = np.random.default_rng(3)
    x = rng.normal(0.0, 0.5, int(600 * FS))
    f, ts, s = dsp.stft_spectrogram(x, FS, win_s=4.0, hop_s=1.0)
    inner = (ts > 5) & (ts < ts[-1] - 5)
    # each frame integrates to the variance; the white level matches Welch (2 sigma^2 / fs)
    assert np.mean(np.trapezoid(s[:, inner], f, axis=0)) == pytest.approx(0.25, rel=0.03)
    assert np.mean(s[(f > 1) & (f < 19), :][:, inner]) == pytest.approx(2 * 0.25 / FS, rel=0.05)


def test_runs():
    m = np.array([0, 1, 1, 0, 0, 1, 1, 1], bool)
    assert dsp.runs(m) == [(1, 3), (5, 8)]


def test_ellipse_calibration_recovers_circle():
    th = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    circle = np.column_stack([np.cos(th), np.sin(th)]) * 20e-6
    A = np.array([[1.2, 0.15], [0.15, 0.8]])  # soft iron
    c = np.array([-3e-6, 1.5e-6])  # hard iron
    raw = circle @ A.T + c
    center, M = dsp.fit_ellipse_calibration(raw[:, 0], raw[:, 1])
    assert np.allclose(center, c, atol=1e-9)
    cal = (M @ (raw - center).T).T
    rad = np.hypot(*cal.T)
    assert rad.std() / rad.mean() < 1e-6


def test_wrap_pi_range():
    a = np.linspace(-20, 20, 1001)
    w = dsp.wrap_pi(a)
    assert np.all(w >= -np.pi) and np.all(w < np.pi)
    assert np.allclose(np.exp(1j * w), np.exp(1j * a))
