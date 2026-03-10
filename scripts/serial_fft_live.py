from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import serial


CSV_COLUMNS = [
    "pc_ms",
    "ax",
    "ay",
    "az",
    "gx",
    "gy",
    "gz",
    "mx",
    "my",
    "mz",
    "roll",
    "pitch",
    "yaw",
    "temp",
    "ok",
    "ng",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live FFT amplitude monitor from Vibrometer RX serial stream")
    parser.add_argument("--port", required=True, help="Serial port (e.g. COM7)")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate")
    parser.add_argument("--target-hz", type=float, required=True, help="Target frequency (e.g. 2.83 for 170rpm)")
    parser.add_argument("--band-hz", type=float, default=0.4, help="Half bandwidth around target frequency")
    parser.add_argument("--window-sec", type=float, default=4.0, help="Rolling FFT window size in seconds")
    parser.add_argument("--update-hz", type=float, default=4.0, help="Amplitude print update rate")
    parser.add_argument("--axis", choices=["mag", "xy", "ax", "ay", "az"], default="mag", help="Signal used for FFT")
    parser.add_argument("--x-mm", type=float, help="Weight position X for summary output")
    parser.add_argument("--y-mm", type=float, help="Weight position Y for summary output")
    parser.add_argument("--summary-csv", type=Path, help="Append result row (x_mm,y_mm,amplitude,...) on exit")
    parser.add_argument("--max-seconds", type=float, default=0.0, help="Stop automatically after this duration (0 = no limit)")
    return parser.parse_args()


def parse_data_line(line: str) -> dict[str, float] | None:
    parts = [item.strip() for item in line.split(",")]
    if not parts or parts[0] in {"pc_ms", "=== Vibrometer RX for Rotate Test ==="}:
        return None
    if len(parts) != len(CSV_COLUMNS):
        return None

    try:
        values = [float(value) for value in parts]
    except ValueError:
        return None

    return dict(zip(CSV_COLUMNS, values))


def estimate_fs(time_ms: np.ndarray) -> float:
    dt_ms = np.diff(time_ms)
    dt_ms = dt_ms[dt_ms > 0]
    if dt_ms.size < 4:
        raise ValueError("Not enough time samples to estimate fs")
    return 1000.0 / float(np.median(dt_ms))


def select_signal(sample: dict[str, float], axis: str) -> float:
    ax = sample["ax"]
    ay = sample["ay"]
    az = sample["az"]
    if axis == "ax":
        return ax
    if axis == "ay":
        return ay
    if axis == "az":
        return az
    if axis == "xy":
        return float(np.hypot(ax, ay))
    return float(np.sqrt(ax * ax + ay * ay + az * az))


def target_band_amplitude(signal: np.ndarray, fs: float, target_hz: float, band_hz: float) -> float:
    centered = signal - np.mean(signal)
    window = np.hanning(centered.size)
    spectrum = np.fft.rfft(centered * window)
    freqs = np.fft.rfftfreq(centered.size, d=1.0 / fs)

    scale = 2.0 / np.sum(window)
    amplitude = np.abs(spectrum) * scale

    band = (freqs >= target_hz - band_hz) & (freqs <= target_hz + band_hz)
    if not np.any(band):
        return float("nan")
    return float(np.max(amplitude[band]))


def append_summary(path: Path, row: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    pd.DataFrame([row]).to_csv(path, mode="a", header=not exists, index=False)


def main() -> None:
    args = parse_args()

    window_ms = args.window_sec * 1000.0
    update_interval = 1.0 / max(args.update_hz, 0.1)

    times: list[float] = []
    signals: list[float] = []
    amplitudes: list[float] = []

    started = time.monotonic()
    last_update = 0.0

    print(f"Open serial: {args.port} @ {args.baud}")
    print(f"Axis={args.axis}, target={args.target_hz:.3f} Hz ± {args.band_hz:.3f} Hz, window={args.window_sec:.1f}s")

    try:
        with serial.Serial(args.port, args.baud, timeout=0.2) as ser:
            while True:
                line = ser.readline().decode("utf-8", errors="ignore").strip()
                if not line:
                    if args.max_seconds > 0 and time.monotonic() - started >= args.max_seconds:
                        break
                    continue

                sample = parse_data_line(line)
                if sample is None:
                    continue

                t = sample["pc_ms"]
                s = select_signal(sample, args.axis)
                times.append(t)
                signals.append(s)

                while times and (t - times[0]) > window_ms:
                    times.pop(0)
                    signals.pop(0)

                if len(times) < 32:
                    continue

                now = time.monotonic()
                if now - last_update < update_interval:
                    continue

                try:
                    fs = estimate_fs(np.asarray(times, dtype=float))
                    amp = target_band_amplitude(np.asarray(signals, dtype=float), fs, args.target_hz, args.band_hz)
                except ValueError:
                    continue

                amplitudes.append(amp)
                last_update = now
                print(f"amp={amp:8.5f}  fs={fs:6.2f}Hz  N={len(times):4d}  ok={int(sample['ok'])} ng={int(sample['ng'])}")

                if args.max_seconds > 0 and now - started >= args.max_seconds:
                    break

    except KeyboardInterrupt:
        print("Interrupted by user")

    if amplitudes:
        amp_array = np.asarray(amplitudes, dtype=float)
        finite = amp_array[np.isfinite(amp_array)]
        if finite.size > 0:
            amp_median = float(np.median(finite))
            amp_max = float(np.max(finite))
            print(f"summary: median={amp_median:.5f}, max={amp_max:.5f}, samples={finite.size}")

            if args.summary_csv is not None:
                if args.x_mm is None or args.y_mm is None:
                    raise ValueError("--summary-csv を使う場合は --x-mm と --y-mm を指定してください")
                append_summary(
                    args.summary_csv,
                    {
                        "timestamp": datetime.now().isoformat(timespec="seconds"),
                        "x_mm": float(args.x_mm),
                        "y_mm": float(args.y_mm),
                        "amplitude": amp_median,
                        "amplitude_max": amp_max,
                        "target_hz": float(args.target_hz),
                        "band_hz": float(args.band_hz),
                        "axis": args.axis,
                        "window_sec": float(args.window_sec),
                    },
                )
                print(f"saved: {args.summary_csv}")
    else:
        print("No valid FFT amplitude was produced. Check serial stream and parameters.")


if __name__ == "__main__":
    main()
