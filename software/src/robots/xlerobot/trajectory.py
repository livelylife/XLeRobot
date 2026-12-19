"""Trajectory recording and gradient trajectory plotting for XLeRobot."""

from __future__ import annotations

import json
import math
import os
from typing import Any, Sequence

from PIL import Image, ImageDraw, ImageFont


COLOR_STOPS: list[tuple[float, tuple[int, int, int]]] = [
    (0.00, (52, 148, 255)),
    (0.20, (0, 212, 255)),
    (0.40, (40, 235, 160)),
    (0.60, (150, 240, 70)),
    (0.80, (255, 214, 0)),
    (1.00, (255, 64, 48)),
]


def gradient_color(fraction: float) -> tuple[int, int, int]:
    """Return an RGB color along the trajectory gradient for progress 0..1."""
    value = max(0.0, min(1.0, float(fraction)))
    for (a, ca), (b, cb) in zip(COLOR_STOPS, COLOR_STOPS[1:]):
        if a <= value <= b:
            t = (value - a) / (b - a) if b > a else 0.0
            return tuple(int(round(ca[i] + (cb[i] - ca[i]) * t)) for i in range(3))
    return COLOR_STOPS[-1][1]


class TrajectoryRecorder:
    """Record odometry messages as JSON lines during a motion run."""

    def __init__(self, path: str, flush_every: int = 20) -> None:
        self.path = path
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        self._file = open(path, "w", encoding="utf-8")
        self._flush_every = flush_every
        self.samples = 0

    def __call__(self, odom_msg: dict[str, Any], action: dict[str, float], timestamp: float) -> None:
        pose = odom_msg["pose"]["pose"]
        metadata = odom_msg["metadata"]
        row = {
            "timestamp": timestamp,
            "x": pose["position"]["x"],
            "y": pose["position"]["y"],
            "theta_deg": metadata["theta_deg"],
            "cmd": {k: float(v) for k, v in action.items()},
            "raw_twist": metadata.get("raw_twist"),
            "imu": metadata.get("imu", {}),
        }
        self._file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.samples += 1
        if self.samples % self._flush_every == 0:
            self._file.flush()

    def close(self) -> None:
        if not self._file.closed:
            self._file.flush()
            self._file.close()


def load_trajectory(path: str) -> list[dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _cumulative_lengths(points: Sequence[tuple[float, float]]) -> list[float]:
    cumulative = [0.0]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        cumulative.append(cumulative[-1] + math.hypot(x1 - x0, y1 - y0))
    return cumulative


def sample_at_fractions(
    points: Sequence[tuple[float, float]], fractions: Sequence[float]
) -> list[tuple[float, float, float]]:
    """Return (x, y, fraction) samples spaced by cumulative path length."""
    if not points:
        return []
    cumulative = _cumulative_lengths(points)
    total = cumulative[-1]
    if total <= 1e-12:
        x, y = points[0]
        return [(x, y, f) for f in fractions]
    samples = []
    index = 0
    for fraction in sorted(fractions):
        target = max(0.0, min(1.0, float(fraction))) * total
        while index + 1 < len(points) - 1 and cumulative[index + 1] < target:
            index += 1
        if index + 1 >= len(points):
            x, y = points[-1]
        else:
            segment = cumulative[index + 1] - cumulative[index]
            ratio = 0.0 if segment <= 1e-12 else (target - cumulative[index]) / segment
            ratio = max(0.0, min(1.0, ratio))
            x = points[index][0] + (points[index + 1][0] - points[index][0]) * ratio
            y = points[index][1] + (points[index + 1][1] - points[index][1]) * ratio
        samples.append((x, y, fraction))
    return samples


def _nice_ticks(low: float, high: float, target: int = 8) -> list[float]:
    span = max(high - low, 1e-9)
    raw = span / max(1, target)
    magnitude = 10.0 ** math.floor(math.log10(raw))
    step = magnitude
    for multiplier in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = multiplier * magnitude
        if span / step <= target + 2:
            break
    first = math.ceil(low / step) * step
    ticks = []
    value = first
    while value <= high + step * 1e-6:
        ticks.append(round(value, 10))
        value += step
    return ticks


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = []
    if bold:
        candidates.append("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
        candidates.append("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
    candidates.append("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    candidates.append("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def plot_trajectory(
    rows: Sequence[dict[str, Any]],
    output_path: str,
    title: str = "XLeRobot IMU-Fused Wheel Odometry Trajectory",
    label_step: float = 0.1,
) -> dict[str, Any]:
    """Render a dark-theme 2D trajectory plot with gradient colors and 0.1 labels."""
    if len(rows) < 2:
        raise ValueError("not enough trajectory samples to plot")
    points = [(float(row["x"]), float(row["y"])) for row in rows]
    cumulative = _cumulative_lengths(points)
    total_length = cumulative[-1]
    durations = float(rows[-1].get("timestamp", 0.0)) - float(rows[0].get("timestamp", 0.0))
    last = rows[-1]
    final_yaw = float(last.get("theta_deg", 0.0))

    ss = 2
    width, height = 1800, 1400
    canvas = Image.new("RGB", (width * ss, height * ss), (11, 15, 23))
    draw = ImageDraw.Draw(canvas)

    left, right, top, bottom = 130, 290, 160, 115
    plot_left, plot_top = left * ss, top * ss
    plot_right, plot_bottom = (width - right) * ss, (height - bottom) * ss
    plot_width = plot_right - plot_left
    plot_height = plot_bottom - plot_top

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span = max(max_x - min_x, max_y - min_y, 0.2)
    pad = max(0.2, 0.10 * span)
    x_low, x_high = min_x - pad, max_x + pad
    y_low, y_high = min_y - pad, max_y + pad
    scale = min(plot_width / (x_high - x_low), plot_height / (y_high - y_low))
    used_w = (x_high - x_low) * scale
    used_h = (y_high - y_low) * scale
    offset_x = plot_left + (plot_width - used_w) / 2.0
    offset_y = plot_top + (plot_height - used_h) / 2.0

    def to_px(x: float, y: float) -> tuple[float, float]:
        return (offset_x + (x - x_low) * scale, offset_y + (y_high - y) * scale)

    # Plot panel and grid
    draw.rounded_rectangle(
        [plot_left, plot_top, plot_right, plot_bottom],
        radius=18 * ss,
        fill=(15, 22, 36),
        outline=(38, 52, 76),
        width=2 * ss,
    )
    for tick in _nice_ticks(x_low, x_high):
        px, _ = to_px(tick, 0.0)
        if plot_left <= px <= plot_right:
            draw.line([(px, plot_top), (px, plot_bottom)], fill=(33, 46, 66), width=1 * ss)
            draw.text(
                (px, plot_bottom + 14 * ss),
                f"{tick:g}",
                font=_load_font(18 * ss),
                fill=(156, 170, 192),
                anchor="ma",
            )
    for tick in _nice_ticks(y_low, y_high):
        _, py = to_px(0.0, tick)
        if plot_top <= py <= plot_bottom:
            draw.line([(plot_left, py), (plot_right, py)], fill=(33, 46, 66), width=1 * ss)
            draw.text(
                (plot_left - 16 * ss, py),
                f"{tick:g}",
                font=_load_font(18 * ss),
                fill=(156, 170, 192),
                anchor="rm",
            )
    draw.text(
        ((plot_left + plot_right) / 2.0, plot_bottom + 56 * ss),
        "x (m)",
        font=_load_font(24 * ss, bold=True),
        fill=(214, 224, 240),
        anchor="ma",
    )
    draw.text(
        (44 * ss, (plot_top + plot_bottom) / 2.0),
        "y (m)",
        font=_load_font(24 * ss, bold=True),
        fill=(214, 224, 240),
        anchor="mm",
    )

    # Trajectory, colored by normalized cumulative path length.
    normalized = [value / total_length if total_length > 1e-12 else 0.0 for value in cumulative]
    pixels = [to_px(x, y) for x, y in points]
    line_width = max(2, int(6 * ss))
    for i in range(len(pixels) - 1):
        progress = 0.5 * (normalized[i] + normalized[i + 1])
        color = gradient_color(progress)
        draw.line([pixels[i], pixels[i + 1]], fill=color, width=line_width)
    # Round joints/end caps by drawing small circles.
    for i in range(len(pixels)):
        color = gradient_color(normalized[i])
        radius = line_width / 2.0
        px, py = pixels[i]
        draw.ellipse([px - radius, py - radius, px + radius, py + radius], fill=color)

    # Progress labels every 0.1 of path length, colored by the same gradient.
    steps = int(round(1.0 / label_step))
    fractions = [min(1.0, i * label_step) for i in range(steps + 1)]
    sampled = sample_at_fractions(points, fractions)
    label_font = _load_font(23 * ss, bold=True)
    occupied: list[tuple[float, float, float, float]] = []
    label_info = []
    for x, y, fraction in sampled:
        text = f"{fraction:.1f}"
        color = gradient_color(fraction)
        px, py = to_px(x, y)
        # Tangent direction from nearby trajectory fractions.
        eps = 0.004
        p0 = sample_at_fractions(points, [max(0.0, fraction - eps)])[0]
        p1 = sample_at_fractions(points, [min(1.0, fraction + eps)])[0]
        tx, ty = to_px(p1[0], p1[1])[0] - to_px(p0[0], p0[1])[0], to_px(p1[0], p1[1])[1] - to_px(p0[0], p0[1])[1]
        tangent_angle = math.atan2(ty, tx) if (abs(tx) + abs(ty)) > 1e-9 else 0.0
        center_x = sum(p[0] for p in pixels) / len(pixels)
        center_y = sum(p[1] for p in pixels) / len(pixels)
        radial_angle = math.atan2(py - center_y, px - center_x)
        candidate_angles = [
            tangent_angle + math.pi / 2.0,
            tangent_angle - math.pi / 2.0,
            radial_angle,
            tangent_angle + math.pi / 4.0,
            tangent_angle - math.pi / 4.0,
            tangent_angle + 3.0 * math.pi / 4.0,
            tangent_angle - 3.0 * math.pi / 4.0,
        ]
        candidates = []
        for distance in (30, 46, 64, 84, 106, 132, 160):
            for angle in candidate_angles:
                candidates.append((distance * ss, angle))
        text_box0 = draw.textbbox((0, 0), text, font=label_font, stroke_width=0)
        text_w = text_box0[2] - text_box0[0]
        text_h = text_box0[3] - text_box0[1]
        best = None
        best_overlap = None
        for distance, angle in candidates:
            cx = px + math.cos(angle) * distance
            cy = py + math.sin(angle) * distance
            box = (cx - text_w / 2.0, cy - text_h / 2.0, cx + text_w / 2.0, cy + text_h / 2.0)
            if not (
                plot_left + 6 * ss <= box[0]
                and box[2] <= plot_right - 6 * ss
                and plot_top + 6 * ss <= box[1]
                and box[3] <= plot_bottom - 6 * ss
            ):
                continue
            overlap = False
            for ox0, oy0, ox1, oy1 in occupied:
                if not (box[2] + 6 * ss < ox0 or box[0] - 6 * ss > ox1 or box[3] + 6 * ss < oy0 or box[1] - 6 * ss > oy1):
                    overlap = True
                    break
            if not overlap:
                best = (cx, cy, box)
                break
            if best_overlap is None:
                best_overlap = (cx, cy, box)
        if best is None:
            best = best_overlap or (px + 30 * ss, py, (px, py, px, py))
        cx, cy, box = best
        occupied.append(box)
        # Leader line and point marker.
        draw.line([(px, py), (cx, cy)], fill=color, width=max(1, int(2 * ss)))
        marker_r = 5 * ss
        draw.ellipse(
            [px - marker_r, py - marker_r, px + marker_r, py + marker_r],
            fill=color,
            outline=(245, 248, 255),
            width=max(1, int(2 * ss)),
        )
        draw.text(
            (cx, cy),
            text,
            font=label_font,
            fill=color,
            anchor="mm",
            stroke_width=max(1, int(3 * ss)),
            stroke_fill=(245, 248, 255),
        )
        label_info.append({"fraction": fraction, "x": x, "y": y, "color": color})

    # Start / end markers.
    sx, sy = pixels[0]
    ex, ey = pixels[-1]
    start_r = 9 * ss
    draw.ellipse(
        [sx - start_r, sy - start_r, sx + start_r, sy + start_r],
        fill=(68, 200, 120),
        outline=(245, 248, 255),
        width=max(1, int(3 * ss)),
    )
    end_r = 9 * ss
    draw.polygon(
        [
            (ex, ey - end_r),
            (ex + end_r, ey),
            (ex, ey + end_r),
            (ex - end_r, ey),
        ],
        fill=(255, 80, 64),
        outline=(245, 248, 255),
    )

    # Colorbar.
    bar_left = (width - right + 45) * ss
    bar_right = bar_left + 34 * ss
    bar_top = (top + 80) * ss
    bar_bottom = (height - bottom - 40) * ss
    bar_height = int(bar_bottom - bar_top)
    gradient_strip = Image.new("RGB", (1, max(1, bar_height)))
    strip_pixels = gradient_strip.load()
    for row_index in range(max(1, bar_height)):
        fraction = 1.0 - row_index / max(1, bar_height - 1)
        strip_pixels[0, row_index] = gradient_color(fraction)
    gradient_strip = gradient_strip.resize((int(bar_right - bar_left), bar_height))
    canvas.paste(gradient_strip, (int(bar_left), int(bar_top)))
    draw.rectangle([bar_left, bar_top, bar_right, bar_bottom], outline=(160, 174, 196), width=2 * ss)
    draw.text(
        ((bar_left + bar_right) / 2.0, bar_top - 18 * ss),
        "Progress",
        font=_load_font(20 * ss, bold=True),
        fill=(214, 224, 240),
        anchor="ms",
    )
    for value in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        ty = bar_top + (1.0 - value) * (bar_bottom - bar_top)
        draw.line([(bar_right, ty), (bar_right + 10 * ss, ty)], fill=(160, 174, 196), width=2 * ss)
        draw.text(
            (bar_right + 16 * ss, ty),
            f"{value:.1f}",
            font=_load_font(18 * ss),
            fill=(190, 202, 220),
            anchor="lm",
        )

    # Header and legend.
    draw.text((left * ss, 42 * ss), title, font=_load_font(36 * ss, bold=True), fill=(238, 243, 252))
    subtitle = (
        f"Path {total_length:.2f} m  |  Duration {durations:.1f} s  |  "
        f"Final pose x={float(last['x']):.3f} m, y={float(last['y']):.3f} m, yaw={final_yaw:.1f}°"
    )
    draw.text((left * ss, 94 * ss), subtitle, font=_load_font(21 * ss), fill=(154, 170, 194))
    legend_x = plot_left + 24 * ss
    legend_y = plot_top + 24 * ss
    draw.ellipse([legend_x, legend_y, legend_x + 16 * ss, legend_y + 16 * ss], fill=(68, 200, 120))
    draw.text((legend_x + 26 * ss, legend_y + 8 * ss), "Start", font=_load_font(18 * ss), fill=(200, 212, 228), anchor="lm")
    legend_x2 = legend_x + 125 * ss
    r = 8 * ss
    cy2 = legend_y + 8 * ss
    draw.polygon([(legend_x2 + r, cy2 - r), (legend_x2 + 2 * r, cy2), (legend_x2 + r, cy2 + r), (legend_x2, cy2)], fill=(255, 80, 64))
    draw.text((legend_x2 + 2 * r + 10 * ss, cy2), "End", font=_load_font(18 * ss), fill=(200, 212, 228), anchor="lm")

    final_image = canvas.resize((width, height), Image.Resampling.LANCZOS)
    directory = os.path.dirname(output_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    final_image.save(output_path)
    return {
        "image_path": output_path,
        "total_length_m": total_length,
        "duration_s": durations,
        "final_pose": {
            "x": float(last["x"]),
            "y": float(last["y"]),
            "theta_deg": final_yaw,
        },
        "labels": label_info,
    }
