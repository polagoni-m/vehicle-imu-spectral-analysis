"""Yaw filters on synthetic data, CDR decoding round-trip, and the committed extract."""

import struct
from pathlib import Path

import numpy as np
import pytest

from imu_spectral import bag
from imu_spectral.dsp import wrap_pi
from imu_spectral.segments import find_segments, gps_course, gps_speed
from imu_spectral.yaw import complementary_yaw, kalman_yaw, mag_heading

FS = 40.0
DATA = Path(__file__).resolve().parents[1] / "data"


def _synthetic_drive(seed=0, n=24_000, bias=0.01):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    true_rate = 0.2 * np.sin(2 * np.pi * t / 60.0)
    yaw_true = wrap_pi(np.cumsum(true_rate) / FS)
    gyro = true_rate + bias + rng.normal(0, 0.002, n)
    mag = wrap_pi(yaw_true + rng.normal(0, np.deg2rad(3.0), n))
    return t, yaw_true, gyro, mag


def test_kalman_estimates_constant_gyro_bias():
    t, yaw_true, gyro, mag = _synthetic_drive(bias=0.01)
    yaw, b, sd = kalman_yaw(t, gyro, mag, 0.002**2 / FS, 1e-10, np.deg2rad(3.0) ** 2)
    assert b[-1] == pytest.approx(0.01, abs=1e-3)
    err = np.rad2deg(wrap_pi(yaw - yaw_true))[2000:]
    assert np.sqrt(np.mean(err**2)) < 1.0
    assert sd[-1] < sd[0]


def test_kalman_beats_raw_gyro_and_raw_mag():
    t, yaw_true, gyro, mag = _synthetic_drive(seed=1, bias=0.005)
    yaw_kf, _, _ = kalman_yaw(t, gyro, mag, 0.002**2 / FS, 1e-10, np.deg2rad(3.0) ** 2)
    yaw_gyro = wrap_pi(np.cumsum(gyro) / FS)

    def rms(y):
        return np.sqrt(np.mean(np.rad2deg(wrap_pi(y - yaw_true))[2000:] ** 2))

    assert rms(yaw_kf) < rms(mag) / 3
    assert rms(yaw_kf) < rms(yaw_gyro) / 3


def test_complementary_filter_tracks_and_smooths():
    t, yaw_true, gyro, mag = _synthetic_drive(seed=2, bias=0.0)
    y = complementary_yaw(t, gyro, mag, tau_s=5.0)
    err = np.rad2deg(wrap_pi(y - yaw_true))[400:]
    assert np.sqrt(np.mean(err**2)) < 1.0  # mag noise is 3 deg


def test_mag_heading_quadrants():
    # body x forward, y right, z down: field along +x -> 0; along -y -> +90 deg (heading east)
    assert mag_heading(1.0, 0.0) == pytest.approx(0.0)
    assert mag_heading(0.0, -1.0) == pytest.approx(np.pi / 2)


def test_gps_speed_and_course():
    t = np.arange(5.0)
    east = 3.0 * t
    north = 4.0 * t
    _, v = gps_speed(t, east, north)
    _, c = gps_course(t, east, north)
    assert np.allclose(v, 5.0)
    assert np.allclose(c, np.arctan2(3, 4))


def test_find_segments_on_synthetic_profile():
    t = np.arange(int(120 * FS)) / FS
    v = np.where(t < 40, 0.0, np.where(t < 80, 6.0, 0.0))
    gz = np.zeros_like(t)
    stopped, moving = find_segments(t, gz, v, FS)
    assert len(stopped) == 2 and len(moving) == 1
    a, b = moving[0]
    assert t[a] == pytest.approx(42.0, abs=0.1) and t[b - 1] == pytest.approx(78.0, abs=0.1)


def _cdr_string(s: bytes, buf: bytearray):
    while (len(buf) - 4) % 4:
        buf += b"\x00"
    buf += struct.pack("<I", len(s) + 1) + s + b"\x00"


def _cdr_f64(vals, buf: bytearray):
    while (len(buf) - 4) % 8:
        buf += b"\x00"
    buf += struct.pack(f"<{len(vals)}d", *vals)


def _cdr_header(sec, nsec, frame, buf):
    while (len(buf) - 4) % 4:
        buf += b"\x00"
    buf += struct.pack("<iI", sec, nsec)
    _cdr_string(frame, buf)


def test_decode_imu_roundtrip():
    sentence = "$VNYMR,-080.649,-000.345,+000.872,+00.1481,-00.0009,+00.0107,-00.239,-00.039,"
    sentence += "-09.886,+00.007874,+00.005573,-00.007344*66"
    buf = bytearray(b"\x00\x01\x00\x00")
    _cdr_header(1729520546, 500_000_000, b"IMU1_Frame", buf)
    _cdr_header(0, 0, b"", buf)
    _cdr_f64([0.1, 0.2, 0.3, 0.9], buf)
    _cdr_f64([0.0] * 9, buf)
    _cdr_f64([0.007874, 0.005573, -0.007344], buf)
    _cdr_f64([0.0] * 9, buf)
    _cdr_f64([-0.239, -0.039, -9.886], buf)
    _cdr_f64([0.0] * 9, buf)
    _cdr_header(0, 0, b"", buf)
    _cdr_f64([1.481e-5, -9e-8, 1.07e-6], buf)
    _cdr_f64([0.0] * 9, buf)
    _cdr_string(sentence.encode(), buf)
    s = bag.decode_imu(bytes(buf))
    assert s.stamp == pytest.approx(1729520546.5)
    assert s.gyro == pytest.approx((0.007874, 0.005573, -0.007344))
    assert s.accel == pytest.approx((-0.239, -0.039, -9.886))
    assert s.raw == sentence
    assert bag.nmea_checksum_ok(s.raw)
    v = bag.parse_vnymr(s.raw)
    assert v[0] == pytest.approx(-80.649) and v[-1] == pytest.approx(-0.007344)


def test_decode_gps_roundtrip():
    buf = bytearray(b"\x00\x01\x00\x00")
    _cdr_header(10, 0, b"GPS1_Frame", buf)
    _cdr_f64([42.0, -71.0], buf)
    buf += b"\x01"
    _cdr_f64([16.5, 327852.2, 4689363.8], buf)
    buf += struct.pack("<I", 19)
    _cdr_string(b"T", buf)
    g = bag.decode_gps(bytes(buf))
    assert (g.lat, g.lon, g.alt) == (42.0, -71.0, 16.5)
    assert g.easting == pytest.approx(327852.2) and g.zone == 19 and g.letter == "T"


def test_checksum_rejects_corruption():
    good = "$VNYMR,-080.649,-000.345,+000.872,+00.1481,-00.0009,+00.0107,-00.239,-00.039,"
    good += "-09.886,+00.007874,+00.005573,-00.007344*66"
    assert bag.nmea_checksum_ok(good)
    assert not bag.nmea_checksum_ok(good.replace("080.649", "080.648"))
    assert not bag.nmea_checksum_ok("no sentence")


@pytest.mark.skipif(not (DATA / "drive.npz").exists(), reason="extract not present")
def test_committed_extract_is_40hz_and_consistent():
    d = np.load(DATA / "drive.npz")
    n = d["t"].size
    assert d["gyro"].shape == d["accel"].shape == d["mag"].shape == (n, 3)
    dt = np.diff(d["t"])
    assert np.all(dt > 0)
    assert (n - 1) / (d["t"][-1] - d["t"][0]) == pytest.approx(40.0, rel=1e-3)
    # accelerometer z is close to -g on average (z axis points down)
    assert np.mean(d["accel"][:, 2]) == pytest.approx(-9.75, abs=0.2)
    assert d["gps_t"].size > 0.9 * (d["t"][-1] / 1.0)
