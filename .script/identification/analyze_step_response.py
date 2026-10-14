#!/usr/bin/env python3
"""Analyze real yaw step-response logs produced by StepTestController.

The controller CSV contains:
    update_count, elapsed_s, <control_torque>, <torque>, <velocity>, <angle>,
    phase, step_index, setpoint

The script intentionally uses only the Python standard library so it can run in
the same minimal containers used for the remote robot.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean, median
from typing import Any


def wrap_pi(value: float) -> float:
    value = math.remainder(value, 2.0 * math.pi)
    if value <= -math.pi:
        value += 2.0 * math.pi
    return value


def radians_to_degrees(value: float) -> float:
    return value * 180.0 / math.pi


def finite(value: float) -> bool:
    return math.isfinite(value)


def find_column(
    fieldnames: list[str], explicit: str | None, candidates: list[str]
) -> str | None:
    if explicit:
        if explicit in fieldnames:
            return explicit
        raise SystemExit(
            f"requested column '{explicit}' not found; available columns: {fieldnames}"
        )

    for candidate in candidates:
        if candidate in fieldnames:
            return candidate

    for candidate in candidates:
        for name in fieldnames:
            if name.endswith(candidate):
                return name

    return None


def parse_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def read_series(
    path: Path,
    dt: float,
    time_column: str | None,
    angle_column: str | None,
    setpoint_column: str | None,
    torque_column: str | None,
    phase_column: str | None,
    step_index_column: str | None,
) -> tuple[
    list[float],
    list[float],
    list[float],
    list[float],
    list[str],
    list[int],
]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    if not rows:
        raise SystemExit(f"CSV file is empty: {path}")

    angle_col = find_column(fieldnames, angle_column, ["/gimbal/yaw/angle", "angle"])
    setpoint_col = find_column(fieldnames, setpoint_column, ["setpoint"])
    torque_col = find_column(
        fieldnames, torque_column, ["/gimbal/yaw/control_torque", "control_torque"]
    )
    phase_col = find_column(fieldnames, phase_column, ["phase"])
    step_index_col = find_column(fieldnames, step_index_column, ["step_index"])

    if angle_col is None:
        raise SystemExit(f"no angle column found in {path}; columns={fieldnames}")
    if setpoint_col is None:
        raise SystemExit(f"no setpoint column found in {path}; columns={fieldnames}")

    has_elapsed = "elapsed_s" in fieldnames
    has_index = "index" in fieldnames
    if time_column and time_column not in fieldnames:
        raise SystemExit(f"time column '{time_column}' not found in {path}")
    if not time_column and has_elapsed:
        time_column = "elapsed_s"
    elif not time_column and has_index:
        time_column = "index"

    first_index: int | None = None
    times: list[float] = []
    angles: list[float] = []
    setpoints: list[float] = []
    torques: list[float] = []
    phases: list[str] = []
    step_indices: list[int] = []

    for row in rows:
        angle = parse_float(row.get(angle_col))
        setpoint = parse_float(row.get(setpoint_col))
        torque = parse_float(row.get(torque_col)) if torque_col else 0.0
        if angle is None or setpoint is None:
            continue

        if time_column == "index":
            raw_index = parse_float(row.get("index"))
            if raw_index is None:
                continue
            index = int(raw_index)
            if first_index is None:
                first_index = index
            time = (index - first_index) * dt
        else:
            time = parse_float(row.get(time_column))
            if time is None:
                continue

        times.append(time)
        angles.append(angle)
        setpoints.append(setpoint)
        torques.append(torque if torque is not None else 0.0)
        phases.append(str(row.get(phase_col or "", "")).strip().lower())
        if step_index_col:
            raw_step_index = parse_float(row.get(step_index_col))
            step_indices.append(int(raw_step_index) if raw_step_index is not None else 0)
        else:
            step_indices.append(0)

    if len(times) < 2:
        raise SystemExit(f"too few usable samples in {path}")

    return times, angles, setpoints, torques, phases, step_indices


def unwrap_angles(angles: list[float]) -> list[float]:
    unwrapped: list[float] = []
    last = 0.0
    for value in angles:
        if not unwrapped:
            last = value
        else:
            last += wrap_pi(value - last)
        unwrapped.append(last)
    return unwrapped


def find_step_index(setpoints: list[float], phases: list[str]) -> int | None:
    for index, phase in enumerate(phases):
        if phase in {"step", "step_hold", "kstephold"}:
            return index

    for index in range(1, len(setpoints)):
        if abs(wrap_pi(setpoints[index] - setpoints[index - 1])) > 1e-6:
            return index

    return None


def analyze_series(
    path: Path,
    step_number: int,
    times: list[float],
    angles: list[float],
    setpoints: list[float],
    torques: list[float],
    phases: list[str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    step_index = find_step_index(setpoints, phases)
    if step_index is None:
        raise SystemExit(f"no step transition found in {path}")
    if step_index == 0:
        raise SystemExit(f"step transition occurs on the first sample in {path}")

    step_time = times[step_index]
    continuous_angles = unwrap_angles(angles)

    initial_indices = [
        i for i in range(step_index) if times[i] >= step_time - args.initial_window
    ]
    if len(initial_indices) < 2:
        initial_indices = list(range(max(0, step_index - 20), step_index))

    final_indices = [
        i for i in range(step_index, len(times)) if times[i] >= times[-1] - args.final_window
    ]
    if len(final_indices) < 2:
        final_indices = list(range(max(step_index, len(times) - 20), len(times)))

    initial_angle = fmean(continuous_angles[i] for i in initial_indices)
    final_angle = fmean(continuous_angles[i] for i in final_indices)
    initial_setpoint = fmean(setpoints[i] for i in initial_indices)
    final_setpoint = fmean(setpoints[i] for i in final_indices)

    setpoint_delta = wrap_pi(final_setpoint - initial_setpoint)
    step_magnitude = abs(setpoint_delta)
    if step_magnitude < 1e-6:
        raise SystemExit(f"step magnitude is too small in {path}")

    actual_delta = final_angle - initial_angle
    steady_state_error = wrap_pi(setpoint_delta - actual_delta)

    sign = 1.0 if setpoint_delta >= 0.0 else -1.0
    post_times = times[step_index:]
    normalized = [
        sign * (continuous_angles[i] - initial_angle) / step_magnitude
        for i in range(step_index, len(times))
    ]

    t10: float | None = None
    t90: float | None = None
    for time, value in zip(post_times, normalized):
        if t10 is None and value >= 0.10:
            t10 = time
        if t10 is not None and value >= 0.90:
            t90 = time
            break
    rise_time = (t90 - t10) if (t10 is not None and t90 is not None) else float("nan")

    overshoot = max(normalized) - 1.0
    overshoot_percent = max(0.0, overshoot) * 100.0

    final_normalized = fmean(normalized[i - step_index] for i in final_indices)
    if abs(final_normalized - 1.0) > args.tolerance:
        settling_time = float("inf")
    else:
        last_outside: float | None = None
        for time, value in zip(post_times, normalized):
            if abs(value - 1.0) > args.tolerance:
                last_outside = time
        settling_time = (
            (last_outside - step_time) if last_outside is not None else 0.0
        )

    response_torques = [torques[i] for i in range(step_index, len(times))]
    peak_torque = max(abs(value) for value in response_torques)
    torque_rms = math.sqrt(fmean(value * value for value in response_torques))

    saturation_rate = 0.0
    if args.torque_limit > 0.0:
        threshold = args.torque_limit * 0.98
        saturated = sum(abs(value) >= threshold for value in response_torques)
        saturation_rate = saturated / len(response_torques) * 100.0

    return {
        "path": str(path),
        "step_index": step_number,
        "step_time_s": step_time,
        "step_magnitude_deg": radians_to_degrees(step_magnitude),
        "initial_angle_deg": radians_to_degrees(initial_angle),
        "final_angle_deg": radians_to_degrees(final_angle),
        "steady_state_error_deg": radians_to_degrees(steady_state_error),
        "rise_time_10_90_s": rise_time,
        "overshoot_percent": overshoot_percent,
        "settling_time_s": settling_time,
        "peak_torque_nm": peak_torque,
        "rms_torque_nm": torque_rms,
        "saturation_rate_percent": saturation_rate,
    }


def analyze_csv(path: Path, args: argparse.Namespace) -> list[dict[str, Any]]:
    times, angles, setpoints, torques, phases, step_indices = read_series(
        path,
        args.dt,
        args.time_column,
        args.angle_column,
        args.setpoint_column,
        args.torque_column,
        args.phase_column,
        args.step_index_column,
    )

    unique_steps = sorted(set(step_indices))
    if len(unique_steps) <= 1:
        return [
            analyze_series(path, unique_steps[0], times, angles, setpoints, torques, phases, args)
        ]

    metrics: list[dict[str, Any]] = []
    for step_number in unique_steps:
        indices = [i for i, value in enumerate(step_indices) if value == step_number]
        if len(indices) < 2:
            continue
        metrics.append(
            analyze_series(
                path,
                step_number,
                [times[i] for i in indices],
                [angles[i] for i in indices],
                [setpoints[i] for i in indices],
                [torques[i] for i in indices],
                [phases[i] for i in indices],
                args,
            )
        )
    return metrics


def format_metric(metric: dict[str, Any]) -> str:
    return (
        f"step_index={metric['step_index']}, "
        f"step={metric['step_magnitude_deg']:.3f} deg, "
        f"steady_err={metric['steady_state_error_deg']:.3f} deg, "
        f"rise={metric['rise_time_10_90_s']:.3f} s, "
        f"overshoot={metric['overshoot_percent']:.1f} %, "
        f"settle={metric['settling_time_s']:.3f} s, "
        f"peak_torque={metric['peak_torque_nm']:.2f} Nm, "
        f"rms_torque={metric['rms_torque_nm']:.2f} Nm, "
        f"saturation={metric['saturation_rate_percent']:.1f} %"
    )


def aggregate(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    numeric_keys = [
        "rise_time_10_90_s",
        "overshoot_percent",
        "settling_time_s",
        "steady_state_error_deg",
        "peak_torque_nm",
        "rms_torque_nm",
        "saturation_rate_percent",
    ]

    summary: dict[str, Any] = {"runs": len(metrics)}
    for key in numeric_keys:
        values = [metric[key] for metric in metrics if finite(metric[key])]
        if not values:
            summary[key] = {"median": None, "min": None, "max": None}
            continue
        summary[key] = {
            "median": median(values),
            "min": min(values),
            "max": max(values),
        }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_paths", nargs="+", type=Path, help="StepTestController CSV files")
    parser.add_argument("--dt", type=float, default=0.001, help="Sample period when using index")
    parser.add_argument("--time-column", help="Override time column")
    parser.add_argument("--angle-column", help="Override angle column")
    parser.add_argument("--setpoint-column", help="Override setpoint column")
    parser.add_argument("--torque-column", help="Override torque column")
    parser.add_argument("--phase-column", help="Override phase column")
    parser.add_argument("--step-index-column", help="Override step index column")
    parser.add_argument("--initial-window", type=float, default=1.0)
    parser.add_argument("--final-window", type=float, default=1.0)
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--torque-limit", type=float, default=4.0)
    parser.add_argument("--json-output", type=Path, help="Write full JSON report")
    args = parser.parse_args()

    metrics = [
        metric
        for path in args.csv_paths
        for metric in analyze_csv(path, args)
    ]

    for metric in metrics:
        print(f"{metric['path']}: {format_metric(metric)}")

    report: dict[str, Any] = {"runs": metrics}
    if len(metrics) > 1:
        report["aggregate"] = aggregate(metrics)
        print("\nAggregate median [min, max]:")
        for key, values in report["aggregate"].items():
            if key == "runs":
                continue
            median_value = values.get("median")
            min_value = values.get("min")
            max_value = values.get("max")
            if median_value is None:
                print(f"{key}: no finite samples")
            else:
                print(f"{key}: {median_value:.3f} [{min_value:.3f}, {max_value:.3f}]")

    if args.json_output:
        args.json_output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
