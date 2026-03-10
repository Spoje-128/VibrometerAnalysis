from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


REQUIRED_COLUMNS = {"pc_ms", "ax", "ay", "az", "x_mm", "y_mm"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute FFT amplitude around target frequency and draw 2D heatmap")
    parser.add_argument("--input", type=Path, required=True, help="Input CSV path")
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument("--target-hz", type=float, required=True, help="Target frequency (e.g. 2.83 for 170rpm)")
    parser.add_argument("--band-hz", type=float, default=0.4, help="Half band width around target frequency")
    return parser.parse_args()


def estimate_fs(pc_ms: np.ndarray) -> float:
    dt_ms = np.diff(pc_ms)
    dt_ms = dt_ms[dt_ms > 0]
    if dt_ms.size == 0:
        raise ValueError("Cannot estimate sampling rate from pc_ms")
    median_dt_s = np.median(dt_ms) / 1000.0
    return 1.0 / median_dt_s


def target_band_amplitude(signal: np.ndarray, fs: float, target_hz: float, band_hz: float) -> float:
    centered = signal - np.mean(signal)
    window = np.hanning(centered.size)
    win_signal = centered * window

    spectrum = np.fft.rfft(win_signal)
    freqs = np.fft.rfftfreq(win_signal.size, d=1.0 / fs)

    scale = 2.0 / np.sum(window)
    amp = np.abs(spectrum) * scale

    mask = (freqs >= target_hz - band_hz) & (freqs <= target_hz + band_hz)
    if not np.any(mask):
        return float("nan")
    return float(np.nanmax(amp[mask]))


def run(input_csv: Path, output_dir: Path, target_hz: float, band_hz: float) -> None:
    df = pd.read_csv(input_csv)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    output_dir.mkdir(parents=True, exist_ok=True)

    if df.empty:
        raise ValueError("Input CSV has no rows")

    fs = estimate_fs(df["pc_ms"].to_numpy(dtype=float))
    acc_mag = np.sqrt(df["ax"].to_numpy(dtype=float) ** 2 + df["ay"].to_numpy(dtype=float) ** 2 + df["az"].to_numpy(dtype=float) ** 2)

    amplitude = target_band_amplitude(acc_mag, fs, target_hz, band_hz)

    x_mm = float(df["x_mm"].iloc[0])
    y_mm = float(df["y_mm"].iloc[0])

    summary = pd.DataFrame(
        {
            "x_mm": [x_mm],
            "y_mm": [y_mm],
            "amplitude": [amplitude],
            "target_hz": [target_hz],
            "estimated_fs_hz": [fs],
        }
    )
    summary_path = output_dir / "fft_summary.csv"
    summary.to_csv(summary_path, index=False)

    pivot = summary.pivot(index="y_mm", columns="x_mm", values="amplitude")

    plt.figure(figsize=(7, 5))
    sns.heatmap(pivot, annot=True, fmt=".4f", cmap="viridis", cbar_kws={"label": "Amplitude"})
    plt.title(f"Amplitude Heatmap around {target_hz:.2f} Hz")
    plt.xlabel("x_mm")
    plt.ylabel("y_mm")
    plt.tight_layout()
    plt.savefig(output_dir / "heatmap.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    args = parse_args()
    run(args.input, args.output, args.target_hz, args.band_hz)
