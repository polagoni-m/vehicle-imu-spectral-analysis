"""Minimal reader for the lab's ROS 2 sqlite3 bags (no ROS installation needed).

The bags hold two custom message types from the course driver package:

* ``nav_interfaces/msg/IMUmsg``: ``std_msgs/Header header``, ``sensor_msgs/Imu imu``,
  ``sensor_msgs/MagneticField mag_field``, ``string raw_imu`` (the VectorNav ``$VNYMR``
  ASCII sentence the driver parsed).
* ``nav_interfaces/msg/GPSmsg``: ``std_msgs/Header header``, latitude, longitude, a one-byte
  field (not used here), altitude, UTM easting/northing, UTM zone and UTM letter.

Payloads are little-endian CDR. A small cursor that honours CDR alignment is enough to
decode them; the layout was checked against the raw ``$VNYMR`` text carried in every IMU
message (see ``scripts/extract.py``).
"""

from __future__ import annotations

import sqlite3
import struct
from dataclasses import dataclass
from pathlib import Path


class CdrCursor:
    """Sequential little-endian CDR reader. Alignment is relative to the payload start."""

    def __init__(self, buf: bytes):
        if buf[:2] != b"\x00\x01":
            raise ValueError("only CDR little-endian payloads are supported")
        self.buf = buf
        self.base = 4  # 4-byte encapsulation header
        self.pos = 4

    def _align(self, n: int) -> None:
        rel = self.pos - self.base
        self.pos += (-rel) % n

    def _unpack(self, fmt: str, size: int):
        self._align(size)
        (val,) = struct.unpack_from("<" + fmt, self.buf, self.pos)
        self.pos += size
        return val

    def int32(self) -> int:
        return self._unpack("i", 4)

    def uint32(self) -> int:
        return self._unpack("I", 4)

    def uint8(self) -> int:
        return self._unpack("B", 1)

    def float64(self) -> float:
        return self._unpack("d", 8)

    def float64s(self, n: int) -> list[float]:
        return [self.float64() for _ in range(n)]

    def string(self) -> str:
        n = self.uint32()
        raw = self.buf[self.pos : self.pos + n]
        self.pos += n
        return raw.rstrip(b"\x00").decode("ascii", errors="replace")

    def header(self) -> tuple[float, str]:
        sec = self.int32()
        nsec = self.uint32()
        frame = self.string()
        return sec + nsec * 1e-9, frame


@dataclass
class ImuSample:
    stamp: float
    quat_xyzw: tuple[float, float, float, float]
    gyro: tuple[float, float, float]
    accel: tuple[float, float, float]
    mag: tuple[float, float, float]
    raw: str


@dataclass
class GpsSample:
    stamp: float
    lat: float
    lon: float
    alt: float
    easting: float
    northing: float
    zone: int
    letter: str


def decode_imu(buf: bytes) -> ImuSample:
    c = CdrCursor(buf)
    stamp, _ = c.header()
    c.header()  # nested sensor_msgs/Imu header (unused by the driver)
    quat = tuple(c.float64s(4))
    c.float64s(9)
    gyro = tuple(c.float64s(3))
    c.float64s(9)
    accel = tuple(c.float64s(3))
    c.float64s(9)
    c.header()  # nested sensor_msgs/MagneticField header
    mag = tuple(c.float64s(3))
    c.float64s(9)
    raw = c.string()
    return ImuSample(stamp, quat, gyro, accel, mag, raw)


def decode_gps(buf: bytes) -> GpsSample:
    c = CdrCursor(buf)
    stamp, _ = c.header()
    lat = c.float64()
    lon = c.float64()
    c.uint8()  # one-byte field between longitude and altitude; not needed here
    alt = c.float64()
    easting = c.float64()
    northing = c.float64()
    zone = c.uint32()
    letter = c.string()
    return GpsSample(stamp, lat, lon, alt, easting, northing, zone, letter)


def nmea_checksum_ok(sentence: str) -> bool:
    """True if the ``*hh`` XOR checksum of a ``$...*hh`` sentence matches."""
    s = sentence.strip()
    if not s.startswith("$") or "*" not in s:
        return False
    body, _, given = s[1:].partition("*")
    calc = 0
    for ch in body.encode("ascii"):
        calc ^= ch
    try:
        return calc == int(given[:2], 16)
    except ValueError:
        return False


def parse_vnymr(sentence: str) -> list[float]:
    """Return the 12 numbers of a ``$VNYMR`` sentence.

    Order: yaw, pitch, roll [deg], mag x/y/z [gauss], accel x/y/z [m/s^2],
    gyro x/y/z [rad/s].
    """
    s = sentence.strip()
    if not s.startswith("$VNYMR"):
        raise ValueError("not a VNYMR sentence")
    fields = s.split("*")[0].split(",")[1:]
    if len(fields) != 12:
        raise ValueError(f"expected 12 fields, got {len(fields)}")
    return [float(f) for f in fields]


def read_topic(db_path: str | Path, topic: str) -> list[tuple[int, bytes]]:
    """Return ``(bag_receive_time_ns, payload)`` rows for one topic, time-ordered."""
    uri = f"file:{Path(db_path).as_posix()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        rows = con.execute(
            "SELECT m.timestamp, m.data FROM messages m JOIN topics t ON m.topic_id = t.id "
            "WHERE t.name = ? ORDER BY m.timestamp",
            (topic,),
        ).fetchall()
    finally:
        con.close()
    return rows
