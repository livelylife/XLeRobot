"""Optional JY61P (WitMotion) IMU support for XLeRobot wheel odometry.

The JY61P is optional: the teleop programs auto-detect it on startup. When it
is present, its fused yaw angle and gravity-projected yaw rate correct wheel
odometry heading. When it is absent, everything falls back to wheel-only
odometry.

Serial framing (115200 bps, 8N1):
    0x55 | type | 8 data bytes | checksum
Types: 0x50 time, 0x51 acceleration, 0x52 angular velocity, 0x53 Euler angle,
0x54 magnetometer. The first six data bytes are three int16 values
(little-endian); the checksum is the low byte of the first 10 bytes sum.
"""

from __future__ import annotations

import glob
import math
import os
import threading
import time
from collections import deque
from typing import Any, Callable, Iterable, Sequence

DEFAULT_JY61P_BAUD = 115200
FRAME_LENGTH = 11
FRAME_TYPES = {0x50: "time", 0x51: "accel", 0x52: "gyro", 0x53: "angle", 0x54: "mag"}
SCALES = {
    "accel": 16.0 / 32768.0,  # g
    "gyro": 2000.0 / 32768.0,  # deg/s
    "angle": 180.0 / 32768.0,  # deg
}


class JY61PParser:
    """Incremental parser for the WitMotion JY61P serial frame format."""

    def __init__(self) -> None:
        self._buffer = bytearray()

    def feed(self, data: bytes) -> list[dict[str, Any]]:
        self._buffer.extend(data)
        frames: list[dict[str, Any]] = []
        while len(self._buffer) >= FRAME_LENGTH:
            start = self._buffer.find(0x55)
            if start < 0:
                self._buffer.clear()
                break
            if start:
                del self._buffer[:start]
            if len(self._buffer) < FRAME_LENGTH:
                break
            type_id = self._buffer[1]
            if type_id not in FRAME_TYPES:
                del self._buffer[0]
                continue
            if (sum(self._buffer[:10]) & 0xFF) != self._buffer[10]:
                del self._buffer[0]
                continue
            frame = bytes(self._buffer[:FRAME_LENGTH])
            del self._buffer[:FRAME_LENGTH]
            frames.append(self._decode(frame, type_id))
        return frames

    @staticmethod
    def _decode(frame: bytes, type_id: int) -> dict[str, Any]:
        raw = tuple(
            int.from_bytes(frame[2 + 2 * i : 4 + 2 * i], "little", signed=True)
            for i in range(3)
        )
        name = FRAME_TYPES[type_id]
        scale = SCALES.get(name)
        values = tuple(value * scale for value in raw) if scale else tuple(float(v) for v in raw)
        return {
            "type": name,
            "type_id": type_id,
            "raw": raw,
            "values": values,
            "timestamp": time.time(),
        }


def candidate_imu_ports(exclude_ports: Iterable[str] = ()) -> list[str]:
    """Return plausible serial ports for the JY61P, excluding robot buses."""
    excluded = {os.path.realpath(p) for p in exclude_ports if p}
    candidates: list[str] = []
    seen: set[str] = set()

    def add(path: str) -> None:
        if not path or not os.path.exists(path):
            return
        real = os.path.realpath(path)
        if real in excluded or real in seen:
            return
        seen.add(real)
        candidates.append(path)

    for preferred in ("/dev/ttyUSB0", "/dev/ttyUSB1", "/dev/ttyJY61P"):
        add(preferred)
    for pattern in ("/dev/ttyUSB*", "/dev/ttyACM*", "/dev/serial/by-id/*"):
        for path in sorted(glob.glob(pattern)):
            add(path)
    return candidates


def probe_jy61p(
    port: str,
    baudrate: int = DEFAULT_JY61P_BAUD,
    probe_seconds: float = 0.6,
    min_frames: int = 5,
) -> dict[str, Any] | None:
    """Open *port* read-only and verify that valid JY61P frames are present."""
    try:
        import serial

        with serial.Serial(port, baudrate, timeout=0.05) as serial_port:
            serial_port.reset_input_buffer()
            parser = JY61PParser()
            counts = {name: 0 for name in FRAME_TYPES.values()}
            accel_magnitudes: list[float] = []
            deadline = time.monotonic() + probe_seconds
            while time.monotonic() < deadline:
                data = serial_port.read(256)
                if not data:
                    continue
                for frame in parser.feed(data):
                    counts[frame["type"]] += 1
                    if frame["type"] == "accel":
                        ax, ay, az = frame["values"]
                        accel_magnitudes.append(math.sqrt(ax * ax + ay * ay + az * az))
            if counts["angle"] < min_frames or counts["gyro"] < min_frames:
                return None
            if accel_magnitudes:
                magnitudes = sorted(accel_magnitudes)
                median = magnitudes[len(magnitudes) // 2]
                if not 0.5 <= median <= 1.5:
                    return None
            return {"port": port, "baudrate": baudrate, "frames": counts}
    except Exception:
        return None


def detect_jy61p(
    ports: str | Sequence[str] | None = None,
    exclude_ports: Iterable[str] = (),
    baudrate: int = DEFAULT_JY61P_BAUD,
    probe_seconds: float = 0.6,
    min_frames: int = 5,
    logger: Callable[[str], None] | None = None,
) -> dict[str, Any] | None:
    """Locate a JY61P sensor. Returns port/baudrate/frame counts or None.

    ``ports`` accepts "auto" (scan candidate serial ports), "none" (disabled),
    a comma-separated string, or a sequence of explicit device paths.
    """
    if isinstance(ports, str):
        requested = ports.strip().lower()
        if requested in ("none", "off", "disabled", "false", "0"):
            return None
        if requested in ("", "auto"):
            candidates = candidate_imu_ports(exclude_ports)
        else:
            candidates = [p.strip() for p in ports.split(",") if p.strip()]
    elif ports is None:
        candidates = candidate_imu_ports(exclude_ports)
    else:
        candidates = [str(p) for p in ports if p]

    excluded = {os.path.realpath(p) for p in exclude_ports if p}
    for port in candidates:
        try:
            if os.path.realpath(port) in excluded:
                continue
        except OSError:
            pass
        if logger is not None:
            logger(f"探测 JY61P 串口 {port} ...")
        result = probe_jy61p(
            port, baudrate=baudrate, probe_seconds=probe_seconds, min_frames=min_frames
        )
        if result is not None:
            if logger is not None:
                logger(f"发现 JY61P: {port} @ {baudrate} bps")
            return result
    return None


class JY61PSensor:
    """Background reader that publishes the latest JY61P sample."""

    def __init__(
        self,
        port: str,
        baudrate: int = DEFAULT_JY61P_BAUD,
        yaw_rate_filter_alpha: float = 0.15,
        median_window: int = 3,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.yaw_rate_filter_alpha = max(0.01, min(1.0, float(yaw_rate_filter_alpha)))
        self._serial_port = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._parser = JY61PParser()
        self._counts = {name: 0 for name in FRAME_TYPES.values()}
        self._accel: tuple[float, float, float] | None = None
        self._gyro: tuple[float, float, float] | None = None
        self._angle: tuple[float, float, float] | None = None
        self._gravity: tuple[float, float, float] | None = None
        self._yaw_rate_degps = 0.0
        self._yaw_rate_ready = False
        self._projected_history: deque[float] = deque(maxlen=max(1, int(median_window)))
        self._yaw_rate_noise_sq = 0.0
        self._yaw_rate_noise_ready = False
        self._last_frame_time: float | None = None
        self._last_sample: dict[str, Any] | None = None
        self._last_error: str | None = None
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def start(self) -> None:
        if self._running:
            return
        import serial

        self._serial_port = serial.Serial(self.port, self.baudrate, timeout=0.05)
        self._serial_port.reset_input_buffer()
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._read_loop, name=f"jy61p-{self.port}", daemon=True
        )
        self._thread.start()
        self._running = True

    def _read_loop(self) -> None:
        while not self._stop_event.is_set():
            serial_port = self._serial_port
            if serial_port is None:
                break
            try:
                data = serial_port.read(256)
            except Exception as exc:  # serial disconnect / close during shutdown
                self._last_error = f"read failed: {exc}"
                break
            if not data:
                continue
            frames = self._parser.feed(data)
            if frames:
                self._ingest(frames)

    def _ingest(self, frames: list[dict[str, Any]]) -> None:
        with self._lock:
            for frame in frames:
                frame_type = frame["type"]
                self._counts[frame_type] += 1
                if frame_type == "accel":
                    ax, ay, az = frame["values"]
                    self._accel = (ax, ay, az)
                    norm = math.sqrt(ax * ax + ay * ay + az * az)
                    if 0.3 <= norm <= 3.0:
                        unit = (ax / norm, ay / norm, az / norm)
                        if self._gravity is None:
                            self._gravity = unit
                        else:
                            alpha = 0.05
                            gx = self._gravity[0] * (1.0 - alpha) + unit[0] * alpha
                            gy = self._gravity[1] * (1.0 - alpha) + unit[1] * alpha
                            gz = self._gravity[2] * (1.0 - alpha) + unit[2] * alpha
                            gnorm = math.sqrt(gx * gx + gy * gy + gz * gz)
                            if gnorm > 1e-6:
                                self._gravity = (gx / gnorm, gy / gnorm, gz / gnorm)
                elif frame_type == "gyro":
                    self._gyro = frame["values"]
                elif frame_type == "angle":
                    self._angle = frame["values"]

                if self._gyro is not None and self._gravity is not None:
                    gx, gy, gz = self._gyro
                    ux, uy, uz = self._gravity
                    # Yaw rate around world vertical, independent of mounting roll/pitch.
                    projected = gx * ux + gy * uy + gz * uz
                    self._projected_history.append(projected)
                    ordered = sorted(self._projected_history)
                    median_value = ordered[len(ordered) // 2]
                    if self._yaw_rate_ready:
                        old_rate = self._yaw_rate_degps
                        alpha = self.yaw_rate_filter_alpha
                        self._yaw_rate_degps = (1.0 - alpha) * old_rate + alpha * median_value
                        residual = median_value - self._yaw_rate_degps
                        if self._yaw_rate_noise_ready:
                            self._yaw_rate_noise_sq = 0.95 * self._yaw_rate_noise_sq + 0.05 * residual * residual
                        else:
                            self._yaw_rate_noise_sq = residual * residual
                            self._yaw_rate_noise_ready = True
                    else:
                        self._yaw_rate_degps = median_value
                        self._yaw_rate_ready = True
                self._last_frame_time = frame["timestamp"]

            if self._angle is not None and self._accel is not None and self._gyro is not None:
                assert self._last_frame_time is not None
                self._last_sample = {
                    "port": self.port,
                    "baudrate": self.baudrate,
                    "timestamp": self._last_frame_time,
                    "accel_g": self._accel,
                    "gyro_dps": self._gyro,
                    "angle_deg": self._angle,
                    "roll_deg": float(self._angle[0]),
                    "pitch_deg": float(self._angle[1]),
                    "yaw_deg": float(self._angle[2]),
                    "yaw_rate_degps": float(self._yaw_rate_degps),
                    "yaw_rate_noise_degps": math.sqrt(max(0.0, self._yaw_rate_noise_sq)),
                    "gravity": self._gravity,
                    "frames": dict(self._counts),
                }

    def latest(self, max_age_s: float = 0.5) -> dict[str, Any] | None:
        """Return a copy of the latest complete sample if it is fresh enough."""
        with self._lock:
            if self._last_sample is None:
                return None
            age = time.time() - float(self._last_sample["timestamp"])
            if age > max_age_s:
                return None
            sample = dict(self._last_sample)
            sample["frames"] = dict(self._last_sample.get("frames", {}))
            sample["sample_age_s"] = age
            return sample

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "port": self.port,
                "baudrate": self.baudrate,
                "running": self._running,
                "frames": dict(self._counts),
                "last_frame_time": self._last_frame_time,
                "error": self._last_error,
            }

    def close(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        self._thread = None
        serial_port = self._serial_port
        self._serial_port = None
        if serial_port is not None:
            try:
                serial_port.close()
            except Exception:
                pass
        self._running = False

    def __enter__(self) -> "JY61PSensor":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
