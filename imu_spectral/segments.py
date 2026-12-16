"""Segmentation of the drive into stopped / moving stretches using GPS speed and the gyro."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .dsp import runs


def gps_speed(gps_t, east, north):
    """Speed (m/s) from consecutive UTM fixes, time-stamped at the interval midpoints."""
    dt = np.diff(gps_t)
    v = np.hypot(np.diff(east), np.diff(north)) / dt
    return 0.5 * (gps_t[1:] + gps_t[:-1]), v


def gps_course(gps_t, east, north):
    """Course over ground (rad, clockwise from grid north) at interval midpoints."""
    return 0.5 * (gps_t[1:] + gps_t[:-1]), np.arctan2(np.diff(east), np.diff(north))


def rolling_std(x, n):
    x = np.asarray(x, float)
    m = ndimage.uniform_filter1d(x, n, mode="nearest")
    m2 = ndimage.uniform_filter1d(x * x, n, mode="nearest")
    return np.sqrt(np.maximum(m2 - m * m, 0.0))


def find_segments(
    t,
    gyro_z,
    v_at_imu,
    fs: float,
    stop_speed: float = 0.05,
    stop_guard_s: float = 3.0,
    stop_gyro_std: float = 0.01,
    move_speed: float = 3.0,
    move_guard_s: float = 2.0,
    min_len_s: float = 10.0,
):
    """Return lists of [start, stop) index pairs for 'stopped' and 'moving' stretches.

    stopped: GPS speed below ``stop_speed`` everywhere within +/- ``stop_guard_s`` and the 2 s
    rolling std of yaw rate below ``stop_gyro_std``.
    moving: GPS speed above ``move_speed`` everywhere within +/- ``move_guard_s``.
    Runs shorter than ``min_len_s`` are dropped.
    """
    g = int(2 * stop_guard_s * fs) + 1
    vmax = ndimage.maximum_filter1d(v_at_imu, g, mode="nearest")
    gstd = rolling_std(gyro_z, int(2 * fs))
    stopped = (vmax < stop_speed) & (gstd < stop_gyro_std)
    gm = int(2 * move_guard_s * fs) + 1
    vmin = ndimage.minimum_filter1d(v_at_imu, gm, mode="nearest")
    moving = vmin > move_speed
    n_min = int(min_len_s * fs)
    keep = lambda rs: [(a, b) for a, b in rs if b - a >= n_min]  # noqa: E731
    return keep(runs(stopped)), keep(runs(moving))
