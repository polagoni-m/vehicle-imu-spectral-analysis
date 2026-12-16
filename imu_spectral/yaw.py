"""Yaw estimators: magnetometer heading, complementary filter, and a 2-state Kalman filter."""

from __future__ import annotations

import numpy as np

from .dsp import wrap_pi


def mag_heading(mx: np.ndarray, my: np.ndarray) -> np.ndarray:
    """Heading (rad) from horizontal magnetometer components, body x forward, y right, z down.

    Not tilt-compensated: road pitch/roll leak into this estimate.
    """
    return np.arctan2(-np.asarray(my), np.asarray(mx))


def complementary_yaw(t, gyro_z, yaw_meas, tau_s: float, yaw0: float | None = None):
    """First-order complementary filter: high-pass the gyro path, low-pass the magnetometer.

    ``yaw[k] = yaw_meas[k] + a * wrap(yaw[k-1] + w dt - yaw_meas[k])`` with
    ``a = tau / (tau + dt)``; the crossover frequency is ``1 / (2 pi tau)``.
    """
    t = np.asarray(t, float)
    out = np.empty_like(t)
    out[0] = yaw_meas[0] if yaw0 is None else yaw0
    for k in range(1, t.size):
        dt = t[k] - t[k - 1]
        a = tau_s / (tau_s + dt)
        pred = out[k - 1] + gyro_z[k] * dt
        out[k] = wrap_pi(yaw_meas[k] + a * wrap_pi(pred - yaw_meas[k]))
    return out


def kalman_yaw(
    t,
    gyro_z,
    yaw_meas,
    gyro_noise_psd: float,
    bias_rw_psd: float,
    meas_var: float,
    yaw0: float | None = None,
    bias0: float = 0.0,
    p0=(0.5, 1e-4),
):
    """Kalman filter with state [yaw, gyro_bias].

    Process: ``yaw' = gyro_z - bias``, ``bias' = white noise``. Measurement: wrapped yaw.
    ``gyro_noise_psd`` [(rad/s)^2/Hz] and ``bias_rw_psd`` [(rad/s^2)^2/Hz] are continuous-time
    noise densities; ``meas_var`` [rad^2] is the per-sample magnetometer-yaw variance.
    Returns yaw (rad), bias (rad/s) and the yaw standard deviation (rad).
    """
    t = np.asarray(t, float)
    n = t.size
    x = np.array([yaw_meas[0] if yaw0 is None else yaw0, bias0], float)
    P = np.diag(p0).astype(float)
    H = np.array([[1.0, 0.0]])
    yaw = np.empty(n)
    bias = np.empty(n)
    sd = np.empty(n)
    yaw[0], bias[0], sd[0] = x[0], x[1], np.sqrt(P[0, 0])
    for k in range(1, n):
        dt = t[k] - t[k - 1]
        F = np.array([[1.0, -dt], [0.0, 1.0]])
        x = np.array([x[0] + (gyro_z[k] - x[1]) * dt, x[1]])
        Q = np.array(
            [
                [gyro_noise_psd * dt + bias_rw_psd * dt**3 / 3, -bias_rw_psd * dt**2 / 2],
                [-bias_rw_psd * dt**2 / 2, bias_rw_psd * dt],
            ]
        )
        P = F @ P @ F.T + Q
        innov = wrap_pi(yaw_meas[k] - x[0])
        S = P[0, 0] + meas_var
        K = P[:, 0] / S
        x = x + K * innov
        x[0] = wrap_pi(x[0])
        P = (np.eye(2) - np.outer(K, H)) @ P
        yaw[k], bias[k], sd[k] = x[0], x[1], np.sqrt(P[0, 0])
    return yaw, bias, sd
