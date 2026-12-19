"""Closed-loop motion control for the XLeRobot omni base (software only).

Uses IMU-fused odometry from ``XLerobot.update_odometry`` to hold heading during
linear moves and to close the loop on in-place turns. Pure software: no extra
hardware is required beyond the base wheel encoders and the optional JY61P.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable


def wrap_deg(angle_deg: float) -> float:
    return (angle_deg + 180.0) % 360.0 - 180.0


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass
class MotionConfig:
    rate_hz: float = 20.0
    max_linear_speed_mps: float = 0.05
    min_linear_speed_mps: float = 0.012
    linear_accel_mps2: float = 0.10
    linear_decel_mps2: float = 0.20
    remaining_approach_gain: float = 2.0  # speed = remaining * gain near the target
    move_tolerance_m: float = 0.004
    move_settle_cycles: int = 8
    heading_kp: float = 0.5  # deg/s correction per deg heading error
    heading_ki: float = 0.04  # deg/s correction per deg*s
    heading_integral_limit: float = 6.0  # deg*s
    heading_correction_limit_degps: float = 4.0
    heading_deadband_deg: float = 0.12
    max_heading_error_deg: float = 8.0  # abort straight motion if heading control is losing the line
    max_angular_speed_degps: float = 20.0
    turn_min_speed_degps: float = 3.0
    turn_tolerance_deg: float = 0.4
    turn_residual_tolerance_deg: float = 0.8
    turn_settle_cycles: int = 8
    stall_window_s: float = 6.0
    stall_min_progress_m: float = 0.005


class MotionController:
    """Step-based closed-loop controller for a connected XLerobot base."""

    def __init__(
        self,
        robot: Any,
        imu_sensor: Any | None = None,
        config: MotionConfig | None = None,
        sample_callback: Callable[[dict[str, Any], dict[str, float], float], None] | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self.robot = robot
        self.imu_sensor = imu_sensor
        self.config = config or MotionConfig()
        self.period = 1.0 / self.config.rate_hz
        self.sample_callback = sample_callback
        self._log = log or print
        self.zero_action = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}

    def log(self, message: str) -> None:
        self._log(message)

    def step(self, action: dict[str, float]) -> dict[str, Any]:
        self.robot.send_action(action)
        time.sleep(self.period)
        now = time.time()
        observation = self.robot.get_observation()
        imu = self.imu_sensor.latest() if self.imu_sensor is not None else None
        message = self.robot.update_odometry(timestamp=now, observation=observation, imu=imu)
        if self.sample_callback is not None:
            self.sample_callback(message, action, now)
        return message

    def settle(self, cycles: int | None = None) -> dict[str, Any] | None:
        message = None
        count = self.config.move_settle_cycles if cycles is None else cycles
        for _ in range(count):
            message = self.step(self.zero_action)
        return message

    def stop(self) -> None:
        try:
            self.robot.send_action(self.zero_action)
        except Exception:
            pass
        try:
            self.robot.stop_base()
        except Exception:
            pass

    def calibrate_imu(self, seconds: float = 1.5) -> dict[str, Any] | None:
        """Hold still and let OdomTracker calibrate the gyro bias."""
        self.robot.reset_odometry(time.time())
        self.log(f"⏳ 静止 {seconds:.1f} 秒校准 IMU 零偏...")
        self.settle(max(1, int(round(seconds * self.config.rate_hz))))
        info = self.robot.odom.last_imu_info
        self.log(
            "IMU: active=" + str(info.get("active"))
            + " bias_calibrated=" + str(info.get("bias_calibrated"))
            + " bias=" + (f"{info.get('bias_dps'):.4f} dps" if info.get("bias_dps") is not None else "n/a")
            + " port=" + str(info.get("port"))
        )
        return info

    def move_forward(
        self,
        distance_m: float,
        label: str = "",
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        cfg = self.config
        dt = self.period
        label = label or "move"
        if timeout_s is None:
            timeout_s = max(20.0, distance_m / cfg.max_linear_speed_mps * 1.8 + 10.0)
        start_x, start_y = self.robot.odom.x, self.robot.odom.y
        target_heading = self.robot.odom.theta
        dir_x, dir_y = math.cos(target_heading), math.sin(target_heading)
        integral_deg_s = 0.0
        last_speed = 0.0
        last_progress = 0.0
        last_progress_time = time.time()
        last_log_time = last_progress_time
        t_start = last_progress_time
        max_heading_error = 0.0
        self.log(f"▶ {label}: 前进 {distance_m * 100:.0f} cm (IMU 航向保持)")
        while True:
            now = time.time()
            elapsed = now - t_start
            if elapsed > timeout_s:
                raise RuntimeError(
                    f"{label}: 超时 {elapsed:.1f}s, progress={last_progress:.3f}m"
                )
            dx = self.robot.odom.x - start_x
            dy = self.robot.odom.y - start_y
            progress = dx * dir_x + dy * dir_y
            remaining = distance_m - progress
            if remaining <= cfg.move_tolerance_m:
                break
            heading_error_deg = wrap_deg(math.degrees(target_heading - self.robot.odom.theta))
            max_heading_error = max(max_heading_error, abs(heading_error_deg))
            if abs(heading_error_deg) > cfg.max_heading_error_deg:
                raise RuntimeError(
                    f"{label}: 航向误差过大 {heading_error_deg:+.1f}° "
                    f"(> {cfg.max_heading_error_deg:.1f}°)，已中止"
                )
            if abs(heading_error_deg) <= cfg.heading_deadband_deg:
                omega_cmd = 0.0
            else:
                integral_deg_s = _clamp(
                    integral_deg_s + heading_error_deg * dt,
                    -cfg.heading_integral_limit,
                    cfg.heading_integral_limit,
                )
                omega_cmd = _clamp(
                    cfg.heading_kp * heading_error_deg + cfg.heading_ki * integral_deg_s,
                    -cfg.heading_correction_limit_degps,
                    cfg.heading_correction_limit_degps,
                )
            desired = min(
                cfg.max_linear_speed_mps,
                max(cfg.min_linear_speed_mps, remaining * cfg.remaining_approach_gain),
            )
            if desired >= last_speed:
                speed = min(desired, last_speed + cfg.linear_accel_mps2 * dt)
            else:
                speed = max(desired, last_speed - cfg.linear_decel_mps2 * dt)
            last_speed = speed
            self.step({"x.vel": speed, "y.vel": 0.0, "theta.vel": omega_cmd})
            now = time.time()
            if now - last_log_time >= 1.0:
                self.log(
                    f"  {label}: progress={progress * 100:.1f} cm, "
                    f"theta={math.degrees(self.robot.odom.theta):.2f}°, "
                    f"err={heading_error_deg:+.2f}°, v={speed:.3f} m/s, w={omega_cmd:+.2f}°/s"
                )
                last_log_time = now
            if progress > last_progress + cfg.stall_min_progress_m:
                last_progress = progress
                last_progress_time = now
            elif now - last_progress_time > cfg.stall_window_s and progress < distance_m - 0.02:
                raise RuntimeError(f"{label}: {cfg.stall_window_s:.0f}s 无进展 (progress={progress:.3f}m)")
        self.settle(cfg.move_settle_cycles)
        dx = self.robot.odom.x - start_x
        dy = self.robot.odom.y - start_y
        final_progress = dx * dir_x + dy * dir_y
        final_heading_error = wrap_deg(math.degrees(target_heading - self.robot.odom.theta))
        duration = time.time() - t_start
        self.log(
            f"⏹ {label}: 完成，位移 {final_progress * 100:.1f} cm，最大航向误差 {max_heading_error:.2f}°，"
            f"结束航向误差 {final_heading_error:+.2f}°，用时 {duration:.1f}s"
        )
        return {
            "label": label,
            "commanded_distance_m": distance_m,
            "distance_m": final_progress,
            "max_heading_error_deg": max_heading_error,
            "final_heading_error_deg": final_heading_error,
            "duration_s": duration,
        }

    def turn_by(
        self,
        delta_deg: float,
        label: str = "",
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        cfg = self.config
        label = label or "turn"
        start_theta = self.robot.odom.theta
        target_rad = start_theta + math.radians(delta_deg)
        target_rad = math.atan2(math.sin(target_rad), math.cos(target_rad))
        initial_error = abs(wrap_deg(math.degrees(target_rad - start_theta)))
        if timeout_s is None:
            timeout_s = max(8.0, abs(delta_deg) / cfg.max_angular_speed_degps * 1.8 + 8.0)
        t_start = time.time()
        last_log_time = t_start
        self.log(
            f"▶ {label}: 旋转 {delta_deg:+.0f}° (目标航向 {math.degrees(target_rad):.1f}°)"
        )
        while True:
            elapsed = time.time() - t_start
            if elapsed > timeout_s:
                raise RuntimeError(f"{label}: 旋转超时 {elapsed:.1f}s")
            error_deg = wrap_deg(math.degrees(target_rad - self.robot.odom.theta))
            if abs(error_deg) <= cfg.turn_tolerance_deg:
                break
            if elapsed > 3.0 and abs(error_deg) > initial_error - 2.0:
                raise RuntimeError(
                    f"{label}: 航向未朝目标变化 (err={error_deg:.1f}°)，已中止"
                )
            speed = math.copysign(
                min(cfg.max_angular_speed_degps, max(cfg.turn_min_speed_degps, abs(error_deg) * 1.5)),
                error_deg,
            )
            self.step({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": speed})
            now = time.time()
            if now - last_log_time >= 1.0:
                self.log(
                    f"  {label}: theta={math.degrees(self.robot.odom.theta):.2f}°, "
                    f"err={error_deg:+.2f}°, cmd={speed:+.1f}°/s"
                )
                last_log_time = now
        self.settle(cfg.turn_settle_cycles)
        error_deg = wrap_deg(math.degrees(target_rad - self.robot.odom.theta))
        if abs(error_deg) > cfg.turn_residual_tolerance_deg:
            self.log(f"  {label}: 停稳后残余 {error_deg:+.2f}°，微调...")
            for _ in range(60):
                error_deg = wrap_deg(math.degrees(target_rad - self.robot.odom.theta))
                if abs(error_deg) <= cfg.turn_tolerance_deg:
                    break
                speed = math.copysign(
                    min(8.0, max(2.5, abs(error_deg) * 1.5)), error_deg
                )
                self.step({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": speed})
            self.settle(cfg.turn_settle_cycles)
        final_theta = self.robot.odom.theta
        turned = wrap_deg(math.degrees(final_theta - start_theta))
        residual = wrap_deg(math.degrees(target_rad - final_theta))
        duration = time.time() - t_start
        self.log(
            f"⏹ {label}: 完成，实际旋转 {turned:+.1f}°，当前航向 {math.degrees(final_theta):.1f}°，"
            f"残差 {residual:+.2f}°，用时 {duration:.1f}s"
        )
        return {
            "label": label,
            "commanded_turn_deg": delta_deg,
            "actual_turn_deg": turned,
            "residual_deg": residual,
            "duration_s": duration,
        }

    def turn_left(self, degrees: float, label: str = "") -> dict[str, Any]:
        return self.turn_by(abs(degrees), label or "左转")

    def turn_right(self, degrees: float, label: str = "") -> dict[str, Any]:
        return self.turn_by(-abs(degrees), label or "右转")

    def drive_and_turn(self, distance_m: float, turn_deg: float, label: str = "") -> dict[str, Any]:
        """Move forward then rotate; convenience helper for path sequences."""
        move = self.move_forward(distance_m, f"{label} 直行" if label else "直行")
        turn = self.turn_by(turn_deg, f"{label} 转向" if label else "转向")
        return {"move": move, "turn": turn}
