"""Odometry helpers for the XLeRobot 3-wheel omni base."""

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


STEPS_PER_DEGREE = 4096.0 / 360.0


def degps_to_raw(degps: float) -> int:
    speed_int = int(round(degps * STEPS_PER_DEGREE))
    return max(min(speed_int, 32767), -32768)


def raw_to_degps(raw_speed: int | float) -> float:
    return float(raw_speed) / STEPS_PER_DEGREE


def normalize_angle(angle_rad: float) -> float:
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def normalize_angle_deg(angle_deg: float) -> float:
    return (angle_deg + 180.0) % 360.0 - 180.0


def yaw_to_quaternion(yaw_rad: float) -> dict[str, float]:
    half_yaw = yaw_rad * 0.5
    return {
        "x": 0.0,
        "y": 0.0,
        "z": math.sin(half_yaw),
        "w": math.cos(half_yaw),
    }


def stamp_from_time(timestamp: float) -> dict[str, int]:
    sec = int(timestamp)
    nanosec = int(round((timestamp - sec) * 1_000_000_000))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    return {"sec": sec, "nanosec": nanosec}


@dataclass
class Omni3Kinematics:
    wheel_radius: float = 0.05
    base_radius: float = 0.125
    wheel_angles_degrees: tuple[float, float, float] = (150.0, 270.0, 30.0)
    correction_degrees: float = -175.0

    def __post_init__(self) -> None:
        angles = np.radians(np.array(self.wheel_angles_degrees, dtype=float))
        self._matrix = np.array([[np.cos(a), np.sin(a), self.base_radius] for a in angles], dtype=float)
        self._matrix_pinv = np.linalg.pinv(self._matrix)
        self._correction_rad = math.radians(self.correction_degrees)

    def _apply_correction(self, x_vel: float, y_vel: float) -> tuple[float, float]:
        c = math.cos(self._correction_rad)
        s = math.sin(self._correction_rad)
        return x_vel * c - y_vel * s, x_vel * s + y_vel * c

    def _remove_correction(self, x_vel: float, y_vel: float) -> tuple[float, float]:
        c = math.cos(-self._correction_rad)
        s = math.sin(-self._correction_rad)
        return x_vel * c - y_vel * s, x_vel * s + y_vel * c

    def body_to_wheel_degps(self, x_vel: float, y_vel: float, theta_degps: float) -> np.ndarray:
        corrected_x, corrected_y = self._apply_correction(x_vel, y_vel)
        body_velocity = np.array([corrected_x, corrected_y, math.radians(theta_degps)], dtype=float)
        wheel_radps = self._matrix.dot(body_velocity) / self.wheel_radius
        return wheel_radps * (180.0 / math.pi)

    def wheel_raw_to_body(self, raw_1: int | float, raw_2: int | float, raw_3: int | float) -> dict[str, float]:
        wheel_degps = np.array([raw_to_degps(raw_1), raw_to_degps(raw_2), raw_to_degps(raw_3)], dtype=float)
        wheel_radps = np.radians(wheel_degps)
        wheel_linear = wheel_radps * self.wheel_radius
        corrected_x, corrected_y, theta_radps = self._matrix_pinv.dot(wheel_linear)
        x_vel, y_vel = self._remove_correction(float(corrected_x), float(corrected_y))
        return {
            "x.vel": x_vel,
            "y.vel": y_vel,
            "theta.vel": math.degrees(float(theta_radps)),
        }


def apply_velocity_deadband(
    vx: float,
    vy: float,
    omega_degps: float,
    linear_deadband: float = 0.003,
    angular_deadband_degps: float = 1.0,
) -> tuple[float, float, float]:
    if abs(vx) < linear_deadband:
        vx = 0.0
    if abs(vy) < linear_deadband:
        vy = 0.0
    if abs(omega_degps) < angular_deadband_degps:
        omega_degps = 0.0
    return vx, vy, omega_degps


@dataclass
class OdomTracker:
    max_dt: float = 0.5
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0
    last_time: float | None = None
    last_dt: float = 0.0

    # Optional IMU heading fusion (JY61P). Without an IMU sample the tracker
    # behaves as wheel-only odometry.
    imu_yaw_weight: float = 0.85  # weight of IMU yaw rate vs wheel yaw rate
    imu_yaw_scale: float = 1.0  # calibrated multiplier for the projected gyro yaw rate
    imu_yaw_angle_weight: float = 0.0  # optional slow pull toward IMU fused yaw; 0 disables (6-axis yaw drifts)
    imu_stationary_gate_degps: float = 0.8  # treat tiny yaw rate as noise when stationary
    imu_bias_calibration_samples: int = 10
    imu_bias_calibration_gate_degps: float = 2.0
    imu_bias_adapt_rate: float = 0.02
    imu_motion_bias_gain: float = 0.02  # slow gyro-bias tracking against wheel yaw while moving
    imu_motion_bias_gate_degps: float = 1.5  # only learn bias when wheel/IMU agree
    imu_motion_bias_innovation_alpha: float = 0.25  # low-pass smoothing for bias innovation
    imu_slip_threshold_degps: float = 10.0  # wheel/IMU disagreement => trust IMU more
    imu_slip_yaw_weight: float = 0.97
    straight_anomaly_gate: bool = False  # disable: LIO confirmed large IMU yaw during slip is real
    imu_straight_anomaly_wheel_max_degps: float = 6.0  # wheel yaw small => straight travel
    imu_straight_anomaly_imu_min_degps: float = 3.0
    imu_straight_anomaly_disagreement_degps: float = 3.0
    imu_max_sample_age_s: float = 0.5
    imu_accel_norm_min_g: float = 0.5  # reject corrupted accelerometer samples
    imu_accel_norm_max_g: float = 1.5

    imu_initialized: bool = False
    imu_yaw_offset_deg: float = 0.0
    imu_last_yaw_deg: float | None = None
    imu_unwrapped_yaw_deg: float = 0.0
    imu_bias_dps: float = 0.0
    imu_bias_samples: list[float] = field(default_factory=list)
    imu_bias_calibrated: bool = False
    imu_bias_innovation_lpf: float = 0.0
    last_imu_info: dict[str, Any] = field(default_factory=dict)

    def reset(self, timestamp: float | None = None) -> None:
        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0
        self.last_time = time_now() if timestamp is None else timestamp
        self.last_dt = 0.0
        self.imu_initialized = False
        self.imu_yaw_offset_deg = 0.0
        self.imu_last_yaw_deg = None
        self.imu_unwrapped_yaw_deg = 0.0
        self.imu_bias_dps = 0.0
        self.imu_bias_samples.clear()
        self.imu_bias_calibrated = False
        self.imu_bias_innovation_lpf = 0.0
        self.last_imu_info = {"enabled": False, "active": False}

    def update(
        self,
        vx: float,
        vy: float,
        omega_degps: float,
        timestamp: float | None = None,
        imu: dict[str, Any] | None = None,
        raw_omega_degps: float | None = None,
    ) -> None:
        now = time_now() if timestamp is None else timestamp
        if self.last_time is None:
            self.last_time = now
            self.last_dt = 0.0
            return

        dt = now - self.last_time
        self.last_time = now
        if dt <= 0:
            self.last_dt = 0.0
            return
        dt = min(dt, self.max_dt)
        self.last_dt = dt

        wheel_stationary = (
            abs(vx) < 1e-12 and abs(vy) < 1e-12 and abs(omega_degps) < 1e-12
        )
        # While moving, use the raw wheel yaw rate for fusion so sub-deadband
        # rotation is not discarded; deadband remains for stationary noise.
        wheel_yaw_degps = (
            float(raw_omega_degps)
            if raw_omega_degps is not None and not wheel_stationary
            else omega_degps
        )
        fused_omega_degps = omega_degps
        imu_info: dict[str, Any] = {
            "enabled": imu is not None,
            "active": False,
            "port": None,
            "bias_calibrated": self.imu_bias_calibrated,
        }
        imu_angle_ready = False
        imu_weight = 0.0
        angle_correction_deg = 0.0
        slip_detected = False
        zupt = False
        imu_straight_anomaly = False

        if imu is not None:
            fresh = True
            sample_ts = imu.get("timestamp")
            if sample_ts is not None:
                try:
                    fresh = abs(now - float(sample_ts)) <= self.imu_max_sample_age_s
                except (TypeError, ValueError):
                    fresh = False
            if fresh and imu.get("accel_g") is not None:
                try:
                    ax, ay, az = (float(v) for v in imu["accel_g"])
                    accel_norm = math.sqrt(ax * ax + ay * ay + az * az)
                    fresh = self.imu_accel_norm_min_g <= accel_norm <= self.imu_accel_norm_max_g
                except (TypeError, ValueError):
                    fresh = False
            yaw_deg = imu.get("yaw_deg")
            yaw_rate_raw = imu.get("yaw_rate_degps")
            if fresh and yaw_deg is not None and yaw_rate_raw is not None:
                yaw_deg = float(yaw_deg)
                yaw_rate_raw = float(yaw_rate_raw)
                imu_info.update(
                    port=imu.get("port"),
                    yaw_deg=yaw_deg,
                    yaw_rate_degps=yaw_rate_raw,
                    yaw_rate_noise_degps=imu.get("yaw_rate_noise_degps"),
                )
                if not self.imu_initialized:
                    # Align the sensor absolute yaw with the current odom yaw.
                    self.imu_initialized = True
                    self.imu_yaw_offset_deg = yaw_deg - math.degrees(self.theta)
                    self.imu_last_yaw_deg = yaw_deg
                    self.imu_unwrapped_yaw_deg = yaw_deg
                else:
                    assert self.imu_last_yaw_deg is not None
                    self.imu_unwrapped_yaw_deg += normalize_angle_deg(yaw_deg - self.imu_last_yaw_deg)
                    self.imu_last_yaw_deg = yaw_deg
                imu_angle_ready = True
                imu_info["active"] = True

                if not self.imu_bias_calibrated:
                    if (
                        wheel_stationary
                        and abs(yaw_rate_raw) <= self.imu_bias_calibration_gate_degps
                    ):
                        self.imu_bias_samples.append(yaw_rate_raw)
                        if len(self.imu_bias_samples) >= self.imu_bias_calibration_samples:
                            samples = sorted(self.imu_bias_samples)
                            mid = len(samples) // 2
                            self.imu_bias_dps = (
                                samples[mid]
                                if len(samples) % 2
                                else 0.5 * (samples[mid - 1] + samples[mid])
                            )
                            self.imu_bias_calibrated = True
                elif (
                    wheel_stationary
                    and abs(yaw_rate_raw - self.imu_bias_dps) <= self.imu_stationary_gate_degps
                ):
                    # Slowly track gyro bias while the robot is at rest.
                    self.imu_bias_dps += self.imu_bias_adapt_rate * (yaw_rate_raw - self.imu_bias_dps)
                elif not wheel_stationary and raw_omega_degps is not None:
                    wheel_ref = float(raw_omega_degps)
                    corrected_imu = yaw_rate_raw - self.imu_bias_dps
                    discrepancy = corrected_imu - wheel_ref
                    if abs(discrepancy) <= self.imu_motion_bias_gate_degps:
                        # While moving, wheel yaw is a drift reference for the gyro bias
                        # (gated off when the two disagree strongly, i.e. wheel slip).
                        clamped = max(
                            -self.imu_motion_bias_gate_degps,
                            min(self.imu_motion_bias_gate_degps, discrepancy),
                        )
                        alpha = self.imu_motion_bias_innovation_alpha
                        self.imu_bias_innovation_lpf = (
                            (1.0 - alpha) * self.imu_bias_innovation_lpf + alpha * clamped
                        )
                        self.imu_bias_dps += (
                            self.imu_motion_bias_gain * self.imu_bias_innovation_lpf
                        )
                    else:
                        self.imu_bias_innovation_lpf *= 0.9
                imu_info["bias_calibrated"] = self.imu_bias_calibrated
                imu_info["bias_dps"] = self.imu_bias_dps
                imu_info["imu_yaw_scale"] = self.imu_yaw_scale
                imu_info["bias_innovation_degps"] = self.imu_bias_innovation_lpf

                if self.imu_bias_calibrated:
                    imu_rate = (yaw_rate_raw - self.imu_bias_dps) * self.imu_yaw_scale
                    if wheel_stationary and abs(imu_rate) <= self.imu_stationary_gate_degps:
                        fused_omega_degps = 0.0
                        imu_weight = 0.0
                        zupt = True
                    elif (
                        self.straight_anomaly_gate
                        and abs(wheel_yaw_degps) <= self.imu_straight_anomaly_wheel_max_degps
                        and abs(imu_rate) >= self.imu_straight_anomaly_imu_min_degps
                        and abs(imu_rate - wheel_yaw_degps) >= self.imu_straight_anomaly_disagreement_degps
                    ):
                        # Straight-travel safeguard: the JY61P occasionally shows a
                        # large motion-induced yaw signal while the wheel encoders
                        # (and user command) indicate straight driving.  Fall back
                        # to the wheel yaw estimate for this step instead of letting
                        # that spurious signal steer the robot.
                        fused_omega_degps = omega_degps
                        imu_weight = 0.0
                        imu_straight_anomaly = True
                    else:
                        discrepancy = abs(imu_rate - wheel_yaw_degps)
                        slip_detected = discrepancy > self.imu_slip_threshold_degps
                        imu_weight = (
                            self.imu_slip_yaw_weight
                            if slip_detected
                            else self.imu_yaw_weight
                        )
                        fused_omega_degps = (
                            imu_weight * imu_rate + (1.0 - imu_weight) * wheel_yaw_degps
                        )
                imu_info["fused_yaw_rate_degps"] = fused_omega_degps
                imu_info["imu_weight"] = imu_weight
                imu_info["slip_detected"] = slip_detected
                imu_info["zupt"] = zupt
                imu_info["imu_straight_anomaly"] = imu_straight_anomaly
                imu_info["wheel_yaw_degps"] = wheel_yaw_degps

        old_theta = self.theta
        theta_after_rate = normalize_angle(
            old_theta + math.radians(fused_omega_degps) * dt
        )
        if imu_angle_ready:
            imu_relative_rad = math.radians(
                self.imu_unwrapped_yaw_deg - self.imu_yaw_offset_deg
            )
            yaw_error = normalize_angle(imu_relative_rad - theta_after_rate)
            angle_correction_deg = math.degrees(self.imu_yaw_angle_weight * yaw_error)
            new_theta = normalize_angle(
                theta_after_rate + self.imu_yaw_angle_weight * yaw_error
            )
        else:
            new_theta = theta_after_rate
        imu_info["angle_correction_deg"] = angle_correction_deg
        self.last_imu_info = imu_info

        # Midpoint heading improves integration on curved paths.
        theta_mid = normalize_angle(
            old_theta + 0.5 * normalize_angle(new_theta - old_theta)
        )
        cos_theta = math.cos(theta_mid)
        sin_theta = math.sin(theta_mid)
        world_vx = cos_theta * vx - sin_theta * vy
        world_vy = sin_theta * vx + cos_theta * vy

        self.x += world_vx * dt
        self.y += world_vy * dt
        self.theta = new_theta

    def as_odometry_dict(
        self,
        timestamp: float,
        vx: float,
        vy: float,
        omega_degps: float,
        frame_id: str = "odom",
        child_frame_id: str = "base_link",
        source: str = "wheel",
    ) -> dict[str, Any]:
        omega_radps = math.radians(omega_degps)
        return {
            "type": "nav_msgs/Odometry",
            "header": {
                "stamp": stamp_from_time(timestamp),
                "frame_id": frame_id,
            },
            "child_frame_id": child_frame_id,
            "pose": {
                "pose": {
                    "position": {"x": self.x, "y": self.y, "z": 0.0},
                    "orientation": yaw_to_quaternion(self.theta),
                }
            },
            "twist": {
                "twist": {
                    "linear": {"x": vx, "y": vy, "z": 0.0},
                    "angular": {"x": 0.0, "y": 0.0, "z": omega_radps},
                }
            },
            "metadata": {
                "theta_deg": math.degrees(self.theta),
                "dt": self.last_dt,
                "source": source,
                "imu": dict(self.last_imu_info),
            },
        }


def time_now() -> float:
    import time

    return time.time()
