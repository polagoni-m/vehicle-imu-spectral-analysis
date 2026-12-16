"""Extract IMU + GPS arrays from the lab's ROS 2 bags into compact .npz files.

Usage:
    python scripts/extract.py --bag-dir <folder with data_*_0.db3> [--out data]

Writes ``data/<name>.npz`` and ``results/extract_report.json`` (timing and integrity checks).
Absolute GPS position is not stored: UTM easting/northing are saved relative to the first fix.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from imu_spectral.bag import decode_gps, decode_imu, nmea_checksum_ok, parse_vnymr, read_topic
from imu_spectral.dsp import timing_stats

BAGS = {
    "drive": "data_driving_0.db3",
    "circles": "data_going_in_circles_0.db3",
}


def extract_one(db: Path) -> tuple[dict, dict]:
    imu_rows = read_topic(db, "/imu")
    gps_rows = read_topic(db, "/gps")

    stamps, bag_t, gyro, accel, mag, ypr = [], [], [], [], [], []
    vn_gyro, vn_accel, vn_mag = [], [], []
    bad_checksum = 0
    for ts, buf in imu_rows:
        s = decode_imu(buf)
        if not nmea_checksum_ok(s.raw):
            bad_checksum += 1
        v = parse_vnymr(s.raw)
        stamps.append(s.stamp)
        bag_t.append(ts * 1e-9)
        gyro.append(s.gyro)
        accel.append(s.accel)
        mag.append(s.mag)
        ypr.append(v[0:3])
        vn_mag.append(v[3:6])
        vn_accel.append(v[6:9])
        vn_gyro.append(v[9:12])

    stamps = np.asarray(stamps)
    bag_t = np.asarray(bag_t)
    gyro, accel, mag = (np.asarray(a) for a in (gyro, accel, mag))
    ypr, vn_gyro, vn_accel, vn_mag = (np.asarray(a) for a in (ypr, vn_gyro, vn_accel, vn_mag))

    gps = [decode_gps(buf) for _, buf in gps_rows]
    g_t = np.array([g.stamp for g in gps])
    east = np.array([g.easting for g in gps])
    north = np.array([g.northing for g in gps])
    alt = np.array([g.alt for g in gps])

    t0 = stamps[0]
    order_ok = bool(np.all(np.diff(stamps) > 0))
    # Cross-check: decoded ROS fields vs the raw VectorNav sentence in the same message.
    mag_ratio = float(np.median(np.abs(vn_mag[:, 0]) / np.maximum(np.abs(mag[:, 0]), 1e-30)))
    checks = {
        "imu_messages": int(len(stamps)),
        "gps_messages": int(len(g_t)),
        "imu_header_stamps_strictly_increasing": order_ok,
        "vnymr_bad_checksums": int(bad_checksum),
        "max_abs_diff_gyro_struct_vs_vnymr_rad_s": float(np.max(np.abs(gyro - vn_gyro))),
        "max_abs_diff_accel_struct_vs_vnymr_m_s2": float(np.max(np.abs(accel - vn_accel))),
        "median_ratio_vnymr_mag_gauss_to_struct_mag": mag_ratio,
        "imu_timing_header_stamp": timing_stats(stamps, nominal_hz=40.0),
        "imu_timing_bag_receive": timing_stats(bag_t, nominal_hz=40.0),
        "gps_timing_header_stamp": timing_stats(g_t, nominal_hz=1.0),
        "gps_fix_unique_positions": int(
            len(np.unique(np.round(east, 3) + 1j * np.round(north, 3)))
        ),
    }
    arrays = {
        "t": stamps - t0,
        "t_bag": bag_t - t0,
        "gyro": gyro.astype(np.float32),
        "accel": accel.astype(np.float32),
        "mag": mag.astype(np.float32),
        "ypr_deg": ypr.astype(np.float32),
        "gps_t": g_t - t0,
        "gps_east": east - east[0],
        "gps_north": north - north[0],
        "gps_alt": alt,
    }
    return arrays, checks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bag-dir", required=True, type=Path)
    ap.add_argument("--out", default=Path("data"), type=Path)
    ap.add_argument("--report", default=Path("results/extract_report.json"), type=Path)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, fname in BAGS.items():
        arrays, checks = extract_one(args.bag_dir / fname)
        out = args.out / f"{name}.npz"
        np.savez_compressed(out, **arrays)
        checks["npz_bytes"] = out.stat().st_size
        report[name] = checks
        tm = checks["imu_timing_header_stamp"]
        print(
            f"{name}: {checks['imu_messages']} IMU msgs, {tm['duration_s']:.1f} s, "
            f"mean rate {tm['mean_rate_hz']:.3f} Hz, gaps>{tm['gap_threshold_s']:.3f}s: "
            f"{tm['n_gaps']}, -> {out} ({checks['npz_bytes'] / 1e6:.2f} MB)"
        )
    args.report.write_text(json.dumps(report, indent=2))
    print(f"report -> {args.report}")


if __name__ == "__main__":
    main()
