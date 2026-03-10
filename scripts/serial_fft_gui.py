from __future__ import annotations

import csv
import os
import sys
import time
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import serial
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)
from serial.tools import list_ports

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
LOG_COLUMNS = CSV_COLUMNS + ["x_mm", "y_mm"]
HEATMAP_SAMPLE_COLUMNS = ["timestamp", "x_mm", "y_mm", "amplitude", "target_hz", "band_hz", "axis"]
REF_ACCEL_MPS2 = 10e-6
GRAVITY_MPS2 = 9.80665
APP_NAME = "VibrometerAnalysis"


def get_default_data_root() -> Path:
    # Keep default storage user-writable for exe distribution.
    base = Path(os.getenv("LOCALAPPDATA", Path.home()))
    root = base / APP_NAME
    root.mkdir(parents=True, exist_ok=True)
    return root


def resolve_storage_path(text: str, default_relative: Path) -> Path:
    path_text = text.strip()
    if not path_text:
        return get_default_data_root() / default_relative
    path = Path(path_text).expanduser()
    if path.is_absolute():
        return path
    return get_default_data_root() / path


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
    ax = sample["ax"] * GRAVITY_MPS2
    ay = sample["ay"] * GRAVITY_MPS2
    az = sample["az"] * GRAVITY_MPS2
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


def compute_spectrum_and_target_amplitude(
    signal: np.ndarray, fs: float, target_hz: float, band_hz: float
) -> tuple[np.ndarray, np.ndarray, float]:
    centered = signal - np.mean(signal)
    window = np.hanning(centered.size)
    spectrum = np.fft.rfft(centered * window)
    freqs = np.fft.rfftfreq(centered.size, d=1.0 / fs)
    scale = 2.0 / np.sum(window)
    amplitude = np.abs(spectrum) * scale

    band = (freqs >= target_hz - band_hz) & (freqs <= target_hz + band_hz)
    if not np.any(band):
        return freqs, amplitude, float("nan")
    return freqs, amplitude, float(np.max(amplitude[band]))


def select_signal_array(df: pd.DataFrame, axis: str) -> np.ndarray:
    ax = df["ax"].to_numpy(dtype=float) * GRAVITY_MPS2
    ay = df["ay"].to_numpy(dtype=float) * GRAVITY_MPS2
    az = df["az"].to_numpy(dtype=float) * GRAVITY_MPS2
    if axis == "ax":
        return ax
    if axis == "ay":
        return ay
    if axis == "az":
        return az
    if axis == "xy":
        return np.hypot(ax, ay)
    return np.sqrt(ax * ax + ay * ay + az * az)


def average_spectrum(signal: np.ndarray, fs: float, segment_sec: float = 2.0, overlap: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    if signal.size < 32:
        raise ValueError("Not enough samples for spectrum")

    centered = signal - np.mean(signal)
    nperseg = int(max(64, round(fs * segment_sec)))
    nperseg = min(nperseg, centered.size)
    if nperseg < 32:
        raise ValueError("Not enough samples for averaged spectrum")

    step = max(1, int(round(nperseg * (1.0 - overlap))))
    window = np.hanning(nperseg)
    scale = 2.0 / np.sum(window)

    spectra = []
    for start in range(0, centered.size - nperseg + 1, step):
        segment = centered[start : start + nperseg]
        spectrum = np.fft.rfft(segment * window)
        amp = np.abs(spectrum) * scale
        spectra.append(amp)

    if not spectra:
        window_full = np.hanning(centered.size)
        spectrum = np.fft.rfft(centered * window_full)
        freqs = np.fft.rfftfreq(centered.size, d=1.0 / fs)
        amp = np.abs(spectrum) * (2.0 / np.sum(window_full))
        return freqs, amp

    avg_amp = np.mean(np.vstack(spectra), axis=0)
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs)
    return freqs, avg_amp


def find_peak(freqs: np.ndarray, amplitude: np.ndarray) -> tuple[float, float]:
    if freqs.size == 0 or amplitude.size == 0:
        return float("nan"), float("nan")
    valid = np.isfinite(freqs) & np.isfinite(amplitude)
    if not np.any(valid):
        return float("nan"), float("nan")

    freqs_v = freqs[valid]
    amps_v = amplitude[valid]
    non_dc = freqs_v > 0.0
    if np.any(non_dc):
        freqs_v = freqs_v[non_dc]
        amps_v = amps_v[non_dc]
    if amps_v.size == 0:
        return float("nan"), float("nan")

    idx = int(np.argmax(amps_v))
    return float(freqs_v[idx]), float(amps_v[idx])


def linear_to_db(amplitude: np.ndarray | float, ref: float = REF_ACCEL_MPS2) -> np.ndarray | float:
    floor = ref * 1e-12
    if np.isscalar(amplitude):
        amp = max(float(amplitude), floor)
        return float(20.0 * np.log10(amp / ref))

    amp_arr = np.asarray(amplitude, dtype=float)
    safe = np.maximum(amp_arr, floor)
    return 20.0 * np.log10(safe / ref)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Vibrometer Serial FFT Monitor")
        self.resize(980, 760)

        self.ser: serial.Serial | None = None
        self.rx_buf = bytearray()

        self.times_ms: deque[float] = deque()
        self.signals: deque[float] = deque()

        self.logging_enabled = False
        self.log_file = None
        self.log_writer = None
        self.heatmap_file = None
        self.heatmap_writer = None
        self.last_amp_update = 0.0
        self.last_valid_amp = float("nan")
        self.last_freqs = np.array([], dtype=float)
        self.last_spectrum = np.array([], dtype=float)
        self.csv_freqs = np.array([], dtype=float)
        self.csv_spectrum = np.array([], dtype=float)
        self.csv_peak_hz = float("nan")
        self.csv_peak_amp = float("nan")
        self.csv_peak_band_hz = float("nan")
        self.csv_peak_band_amp = float("nan")
        self.position_amplitudes: dict[tuple[float, float], list[float]] = defaultdict(list)
        self.heatmap_colorbar = None
        self.heatmap_cbar_ax = None
        self.heatmap_view_limits: tuple[float, float, float, float] | None = None
        self.heatmap_manual_limits: tuple[float, float, float, float] | None = None

        self._build_ui()

        self.timer = QTimer(self)
        self.timer.setInterval(40)
        self.timer.timeout.connect(self.poll_serial)
        self.timer.start()

        self.refresh_ports()
        self.set_default_log_path()
        self.set_default_heatmap_path()
        self.append_log(f"Data root: {get_default_data_root()}")

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        conn_group = QGroupBox("Serial Connection")
        self._configure_collapsible_group(conn_group, expanded=True)
        conn_layout = QGridLayout(conn_group)

        self.port_combo = QComboBox()
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.refresh_ports)

        self.baud_edit = QLineEdit("115200")
        self.connect_button = QPushButton("Connect")
        self.connect_button.clicked.connect(self.toggle_connection)

        conn_layout.addWidget(QLabel("Port"), 0, 0)
        conn_layout.addWidget(self.port_combo, 0, 1)
        conn_layout.addWidget(self.refresh_button, 0, 2)
        conn_layout.addWidget(QLabel("Baud"), 1, 0)
        conn_layout.addWidget(self.baud_edit, 1, 1)
        conn_layout.addWidget(self.connect_button, 1, 2)

        fft_group = QGroupBox("FFT Settings")
        self._configure_collapsible_group(fft_group, expanded=True)
        fft_layout = QFormLayout(fft_group)

        self.target_hz = QDoubleSpinBox()
        self.target_hz.setRange(0.1, 200.0)
        self.target_hz.setDecimals(3)
        self.target_hz.setValue(2.83)

        self.band_hz = QDoubleSpinBox()
        self.band_hz.setRange(0.01, 50.0)
        self.band_hz.setDecimals(3)
        self.band_hz.setValue(0.4)

        self.window_sec = QDoubleSpinBox()
        self.window_sec.setRange(0.5, 30.0)
        self.window_sec.setDecimals(1)
        self.window_sec.setValue(4.0)

        self.update_hz = QDoubleSpinBox()
        self.update_hz.setRange(0.5, 20.0)
        self.update_hz.setDecimals(1)
        self.update_hz.setValue(4.0)

        self.axis_combo = QComboBox()
        self.axis_combo.addItems(["mag", "xy", "ax", "ay", "az"])

        self.amp_view_combo = QComboBox()
        self.amp_view_combo.addItems(["Linear", "dB re 10e-6"])
        self.amp_view_combo.currentIndexChanged.connect(self.refresh_plots)

        fft_layout.addRow("Target Hz", self.target_hz)
        fft_layout.addRow("Band Hz", self.band_hz)
        fft_layout.addRow("Window sec", self.window_sec)
        fft_layout.addRow("Update Hz", self.update_hz)
        fft_layout.addRow("Axis", self.axis_combo)
        fft_layout.addRow("Amplitude View", self.amp_view_combo)

        log_group = QGroupBox("Logging")
        self._configure_collapsible_group(log_group, expanded=True)
        log_layout = QGridLayout(log_group)

        self.log_path_edit = QLineEdit()
        self.browse_button = QPushButton("Browse")
        self.browse_button.clicked.connect(self.choose_log_path)

        self.log_button = QPushButton("Start Logging")
        self.log_button.clicked.connect(self.toggle_logging)

        self.x_mm_spin = QDoubleSpinBox()
        self.x_mm_spin.setRange(-500.0, 500.0)
        self.x_mm_spin.setDecimals(2)
        self.x_mm_spin.setValue(0.0)

        self.y_mm_spin = QDoubleSpinBox()
        self.y_mm_spin.setRange(-500.0, 500.0)
        self.y_mm_spin.setDecimals(2)
        self.y_mm_spin.setValue(0.0)

        self.clear_heatmap_button = QPushButton("Clear Heatmap")
        self.clear_heatmap_button.clicked.connect(self.clear_heatmap_data)

        self.save_spectrum_button = QPushButton("Save Spectrum PNG")
        self.save_spectrum_button.clicked.connect(self.save_spectrum_png)

        self.save_heatmap_button = QPushButton("Save Heatmap PNG")
        self.save_heatmap_button.clicked.connect(self.save_heatmap_png)

        self.heatmap_path_edit = QLineEdit()
        self.heatmap_browse_button = QPushButton("Heatmap CSV")
        self.heatmap_browse_button.clicked.connect(self.choose_heatmap_path)
        self.heatmap_load_button = QPushButton("Load Heatmap")
        self.heatmap_load_button.clicked.connect(self.load_heatmap_csv)

        self.x_min_spin = QDoubleSpinBox()
        self.x_min_spin.setRange(-500.0, 500.0)
        self.x_min_spin.setDecimals(2)
        self.x_min_spin.setValue(-10.0)

        self.x_max_spin = QDoubleSpinBox()
        self.x_max_spin.setRange(-500.0, 500.0)
        self.x_max_spin.setDecimals(2)
        self.x_max_spin.setValue(10.0)

        self.y_min_spin = QDoubleSpinBox()
        self.y_min_spin.setRange(-500.0, 500.0)
        self.y_min_spin.setDecimals(2)
        self.y_min_spin.setValue(-10.0)

        self.y_max_spin = QDoubleSpinBox()
        self.y_max_spin.setRange(-500.0, 500.0)
        self.y_max_spin.setDecimals(2)
        self.y_max_spin.setValue(10.0)

        self.apply_range_button = QPushButton("Apply XY Range")
        self.apply_range_button.clicked.connect(self.apply_manual_heatmap_range)

        self.auto_range_button = QPushButton("Auto XY Range")
        self.auto_range_button.clicked.connect(self.use_auto_heatmap_range)

        log_layout.addWidget(QLabel("CSV Path"), 0, 0)
        log_layout.addWidget(self.log_path_edit, 0, 1)
        log_layout.addWidget(self.browse_button, 0, 2)
        log_layout.addWidget(QLabel("x_mm"), 1, 0)
        log_layout.addWidget(self.x_mm_spin, 1, 1)
        log_layout.addWidget(QLabel("y_mm"), 2, 0)
        log_layout.addWidget(self.y_mm_spin, 2, 1)
        log_layout.addWidget(self.log_button, 3, 1)
        log_layout.addWidget(self.clear_heatmap_button, 3, 2)
        log_layout.addWidget(self.save_spectrum_button, 9, 1)
        log_layout.addWidget(self.save_heatmap_button, 9, 2)
        log_layout.addWidget(QLabel("Heatmap Data"), 4, 0)
        log_layout.addWidget(self.heatmap_path_edit, 4, 1)
        log_layout.addWidget(self.heatmap_browse_button, 4, 2)
        log_layout.addWidget(self.heatmap_load_button, 5, 2)
        log_layout.addWidget(QLabel("x_min/x_max"), 6, 0)
        range_x_row = QHBoxLayout()
        range_x_row.addWidget(self.x_min_spin)
        range_x_row.addWidget(self.x_max_spin)
        log_layout.addLayout(range_x_row, 6, 1, 1, 2)
        log_layout.addWidget(QLabel("y_min/y_max"), 7, 0)
        range_y_row = QHBoxLayout()
        range_y_row.addWidget(self.y_min_spin)
        range_y_row.addWidget(self.y_max_spin)
        log_layout.addLayout(range_y_row, 7, 1, 1, 2)
        log_layout.addWidget(self.apply_range_button, 8, 1)
        log_layout.addWidget(self.auto_range_button, 8, 2)

        csv_group = QGroupBox("CSV Spectrum")
        self._configure_collapsible_group(csv_group, expanded=False)
        csv_layout = QGridLayout(csv_group)
        self.csv_path_edit = QLineEdit()
        self.csv_browse_button = QPushButton("Browse CSV")
        self.csv_browse_button.clicked.connect(self.choose_spectrum_csv)
        self.csv_load_button = QPushButton("Load Spectrum")
        self.csv_load_button.clicked.connect(self.load_spectrum_from_csv)
        self.csv_clear_button = QPushButton("Clear CSV")
        self.csv_clear_button.clicked.connect(self.clear_csv_spectrum)

        csv_layout.addWidget(QLabel("Input CSV"), 0, 0)
        csv_layout.addWidget(self.csv_path_edit, 0, 1)
        csv_layout.addWidget(self.csv_browse_button, 0, 2)
        csv_layout.addWidget(self.csv_load_button, 1, 1)
        csv_layout.addWidget(self.csv_clear_button, 1, 2)

        status_group = QGroupBox("Status")
        self._configure_collapsible_group(status_group, expanded=True)
        status_layout = QFormLayout(status_group)

        self.conn_status = QLabel("Disconnected")
        self.amp_status = QLabel("Amplitude: --")
        self.fs_status = QLabel("Fs: --")
        self.packet_status = QLabel("ok/ng: --")
        self.csv_status = QLabel("CSV Spectrum: --")
        self.peak_status = QLabel("Peak: --")

        status_layout.addRow("Connection", self.conn_status)
        status_layout.addRow("FFT", self.amp_status)
        status_layout.addRow("Sampling", self.fs_status)
        status_layout.addRow("Packets", self.packet_status)
        status_layout.addRow("CSV", self.csv_status)
        status_layout.addRow("Peak", self.peak_status)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)

        spectrum_group = QGroupBox("Spectrum")
        spectrum_layout = QVBoxLayout(spectrum_group)
        self.spectrum_fig = Figure(figsize=(5, 3))
        self.spectrum_canvas = FigureCanvas(self.spectrum_fig)
        self.spectrum_canvas.setMinimumHeight(320)
        self.spectrum_ax = self.spectrum_fig.add_subplot(111)
        self.spectrum_fig.subplots_adjust(left=0.12, right=0.98, bottom=0.18, top=0.9)
        spectrum_layout.addWidget(self.spectrum_canvas)

        heatmap_group = QGroupBox("2.83Hz Amplitude Heatmap")
        self._configure_collapsible_group(heatmap_group, expanded=True)
        heatmap_layout = QVBoxLayout(heatmap_group)
        self.heatmap_fig = Figure(figsize=(5, 3))
        self.heatmap_canvas = FigureCanvas(self.heatmap_fig)
        self.heatmap_ax = self.heatmap_fig.add_subplot(111)
        self.heatmap_fig.subplots_adjust(left=0.12, right=0.84, bottom=0.18, top=0.9)
        self.heatmap_cbar_ax = self.heatmap_fig.add_axes([0.87, 0.18, 0.03, 0.72])
        heatmap_layout.addWidget(self.heatmap_canvas)

        top_row = QHBoxLayout()
        top_row.addWidget(conn_group, 2)
        top_row.addWidget(fft_group, 2)

        root.addLayout(top_row)
        root.addWidget(log_group)
        root.addWidget(csv_group)
        root.addWidget(status_group)
        plot_row = QHBoxLayout()
        plot_row.addWidget(spectrum_group, 1)
        plot_row.addWidget(heatmap_group, 1)
        root.addLayout(plot_row)
        root.addWidget(QLabel("Serial Preview"))
        root.addWidget(self.log_view, 1)

        self.target_hz.valueChanged.connect(self.refresh_plots)
        self.band_hz.valueChanged.connect(self.refresh_plots)
        self.update_spectrum_plot(np.array([], dtype=float), np.array([], dtype=float))
        self.update_heatmap_plot()

    def _configure_collapsible_group(self, group: QGroupBox, expanded: bool = True) -> None:
        group.setCheckable(True)
        group.toggled.connect(lambda checked, g=group: self._set_group_expanded(g, checked))
        group.setChecked(expanded)
        self._set_group_expanded(group, expanded)

    def _set_group_expanded(self, group: QGroupBox, expanded: bool) -> None:
        collapsed_height = 24
        if expanded:
            group.setMinimumHeight(0)
            group.setMaximumHeight(16777215)
        else:
            group.setMinimumHeight(collapsed_height)
            group.setMaximumHeight(collapsed_height)

    def refresh_ports(self) -> None:
        current = self.port_combo.currentText()
        self.port_combo.clear()
        ports = list_ports.comports()
        for port in ports:
            self.port_combo.addItem(port.device)
        idx = self.port_combo.findText(current)
        if idx >= 0:
            self.port_combo.setCurrentIndex(idx)

    def set_default_log_path(self) -> None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_path = get_default_data_root() / "data" / "raw" / f"serial_{stamp}.csv"
        self.log_path_edit.setText(str(default_path))

    def set_default_heatmap_path(self) -> None:
        default_path = get_default_data_root() / "data" / "processed" / "heatmap_samples.csv"
        self.heatmap_path_edit.setText(str(default_path))

    def toggle_connection(self) -> None:
        if self.ser is None:
            self.connect_serial()
        else:
            self.disconnect_serial()

    def connect_serial(self) -> None:
        port = self.port_combo.currentText().strip()
        if not port:
            QMessageBox.warning(self, "Port", "Serial portを選択してください")
            return
        try:
            baud = int(self.baud_edit.text().strip())
        except ValueError:
            QMessageBox.warning(self, "Baud", "Baudは整数で入力してください")
            return

        try:
            self.ser = serial.Serial(port, baudrate=baud, timeout=0)
        except serial.SerialException as exc:
            QMessageBox.critical(self, "Connect error", str(exc))
            return

        self.rx_buf.clear()
        self.times_ms.clear()
        self.signals.clear()
        self.last_valid_amp = float("nan")
        self.connect_button.setText("Disconnect")
        self.conn_status.setText(f"Connected: {port} @ {baud}")
        self.append_log(f"Connected to {port}")

    def disconnect_serial(self) -> None:
        if self.ser is not None:
            try:
                self.ser.close()
            except serial.SerialException:
                pass
        self.ser = None
        self.connect_button.setText("Connect")
        self.conn_status.setText("Disconnected")
        self.append_log("Disconnected")

        if self.logging_enabled:
            self.stop_logging()

    def choose_log_path(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Select log CSV", self.log_path_edit.text(), "CSV (*.csv)")
        if path:
            self.log_path_edit.setText(path)

    def choose_spectrum_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select spectrum CSV", self.csv_path_edit.text(), "CSV (*.csv)")
        if path:
            self.csv_path_edit.setText(path)

    def choose_heatmap_path(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Select heatmap CSV", self.heatmap_path_edit.text(), "CSV (*.csv)")
        if path:
            self.heatmap_path_edit.setText(path)

    def toggle_logging(self) -> None:
        if not self.logging_enabled:
            self.start_logging()
        else:
            self.stop_logging()

    def start_logging(self) -> None:
        if self.ser is None:
            QMessageBox.warning(self, "Logging", "先にSerial接続してください")
            return

        path = resolve_storage_path(self.log_path_edit.text(), Path("data/raw") / "serial_log.csv")
        if not path:
            QMessageBox.warning(self, "Logging", "CSV Pathを指定してください")
            return
        self.log_path_edit.setText(str(path))

        path.parent.mkdir(parents=True, exist_ok=True)
        heatmap_path = resolve_storage_path(
            self.heatmap_path_edit.text(),
            Path("data/processed") / "heatmap_samples.csv",
        )
        if not heatmap_path:
            QMessageBox.warning(self, "Logging", "Heatmap DataのCSV Pathを指定してください")
            return
        self.heatmap_path_edit.setText(str(heatmap_path))
        heatmap_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            self.log_file = path.open("a", newline="", encoding="utf-8")
            self.log_writer = csv.writer(self.log_file)
            if path.stat().st_size == 0:
                self.log_writer.writerow(LOG_COLUMNS)

            self.heatmap_file = heatmap_path.open("a", newline="", encoding="utf-8")
            self.heatmap_writer = csv.writer(self.heatmap_file)
            if heatmap_path.stat().st_size == 0:
                self.heatmap_writer.writerow(HEATMAP_SAMPLE_COLUMNS)
        except OSError as exc:
            QMessageBox.critical(self, "Logging error", str(exc))
            if self.log_file is not None:
                try:
                    self.log_file.close()
                except OSError:
                    pass
            self.log_file = None
            self.log_writer = None
            if self.heatmap_file is not None:
                try:
                    self.heatmap_file.close()
                except OSError:
                    pass
            self.heatmap_file = None
            self.heatmap_writer = None
            return

        self.logging_enabled = True
        self.log_button.setText("Stop Logging")
        self.append_log(f"Logging started: {path}")

    def stop_logging(self) -> None:
        if self.log_file is not None:
            try:
                self.log_file.flush()
                self.log_file.close()
            except OSError:
                pass
        self.log_file = None
        self.log_writer = None

        if self.heatmap_file is not None:
            try:
                self.heatmap_file.flush()
                self.heatmap_file.close()
            except OSError:
                pass
        self.heatmap_file = None
        self.heatmap_writer = None

        self.logging_enabled = False
        self.log_button.setText("Start Logging")
        self.append_log("Logging stopped")

    def append_log(self, text: str) -> None:
        self.log_view.appendPlainText(text)
        block_count = self.log_view.document().blockCount()
        if block_count > 500:
            cursor = self.log_view.textCursor()
            cursor.movePosition(cursor.MoveOperation.Start)
            cursor.select(cursor.SelectionType.BlockUnderCursor)
            cursor.removeSelectedText()
            cursor.deleteChar()

    def poll_serial(self) -> None:
        if self.ser is None:
            return

        try:
            waiting = self.ser.in_waiting
            if waiting <= 0:
                return
            self.rx_buf.extend(self.ser.read(waiting))
        except serial.SerialException as exc:
            self.append_log(f"Serial error: {exc}")
            self.disconnect_serial()
            return

        while True:
            idx = self.rx_buf.find(b"\n")
            if idx < 0:
                break
            raw = self.rx_buf[:idx]
            del self.rx_buf[: idx + 1]

            line = raw.decode("utf-8", errors="ignore").strip()
            if not line:
                continue

            sample = parse_data_line(line)
            if sample is None:
                continue

            if self.logging_enabled and self.log_writer is not None:
                self.log_writer.writerow(
                    [sample[col] for col in CSV_COLUMNS]
                    + [self.x_mm_spin.value(), self.y_mm_spin.value()]
                )

            self.process_sample(sample)

    def process_sample(self, sample: dict[str, float]) -> None:
        t_ms = sample["pc_ms"]
        axis = self.axis_combo.currentText()
        sig = select_signal(sample, axis)

        self.times_ms.append(t_ms)
        self.signals.append(sig)

        window_ms = self.window_sec.value() * 1000.0
        while self.times_ms and (t_ms - self.times_ms[0]) > window_ms:
            self.times_ms.popleft()
            self.signals.popleft()

        self.packet_status.setText(f"ok/ng: {int(sample['ok'])}/{int(sample['ng'])}")

        now = time.monotonic()
        interval = 1.0 / max(self.update_hz.value(), 0.1)
        if now - self.last_amp_update < interval:
            return
        self.last_amp_update = now

        if len(self.times_ms) < 32:
            return

        time_arr = np.asarray(self.times_ms, dtype=float)
        sig_arr = np.asarray(self.signals, dtype=float)

        try:
            fs = estimate_fs(time_arr)
            freqs, spectrum_amp, amp = compute_spectrum_and_target_amplitude(
                sig_arr,
                fs,
                self.target_hz.value(),
                self.band_hz.value(),
            )
        except ValueError:
            return

        self.last_valid_amp = amp
        self.last_freqs = freqs
        self.last_spectrum = spectrum_amp
        amp_view = self._convert_amp_for_display(amp)
        self.amp_status.setText(f"Amplitude: {amp_view:.3f} {self._amp_unit_label()} ({axis})")
        self.fs_status.setText(f"Fs: {fs:.2f} Hz / N={len(sig_arr)}")
        self.update_spectrum_plot(freqs, spectrum_amp)

        if self.logging_enabled and np.isfinite(amp):
            x_val = round(self.x_mm_spin.value(), 2)
            y_val = round(self.y_mm_spin.value(), 2)
            self.position_amplitudes[(x_val, y_val)].append(float(amp))
            if self.heatmap_writer is not None:
                self.heatmap_writer.writerow(
                    [
                        datetime.now().isoformat(timespec="seconds"),
                        x_val,
                        y_val,
                        float(amp),
                        float(self.target_hz.value()),
                        float(self.band_hz.value()),
                        axis,
                    ]
                )
            self.update_heatmap_plot()

        self.append_log(f"amp={amp:.5f}, fs={fs:.2f}, N={len(sig_arr)}")

    def _is_db_mode(self) -> bool:
        return self.amp_view_combo.currentIndex() == 1

    def _convert_amp_for_display(self, value: float) -> float:
        if not np.isfinite(value):
            return float("nan")
        if self._is_db_mode():
            return float(linear_to_db(value))
        return float(value)

    def _convert_amp_array_for_display(self, values: np.ndarray) -> np.ndarray:
        if self._is_db_mode():
            return np.asarray(linear_to_db(values), dtype=float)
        return values

    def _amp_unit_label(self) -> str:
        if self._is_db_mode():
            return "dB"
        return "m/s²"

    def update_spectrum_plot(self, freqs: np.ndarray, amplitude: np.ndarray) -> None:
        self.spectrum_ax.clear()
        has_live = freqs.size > 0 and amplitude.size > 0
        has_csv = self.csv_freqs.size > 0 and self.csv_spectrum.size > 0

        if not has_live and not has_csv:
            self.spectrum_ax.text(0.5, 0.5, "No spectrum yet", ha="center", va="center")
            self.spectrum_ax.set_axis_off()
            self.spectrum_canvas.draw_idle()
            return

        self.spectrum_ax.set_axis_on()
        max_hz_candidates = []
        if has_live:
            amp_plot = self._convert_amp_array_for_display(amplitude)
            self.spectrum_ax.plot(freqs, amp_plot, color="tab:blue", linewidth=1.2, label="Live")
            max_hz_candidates.append(float(freqs[-1]))
        if has_csv:
            csv_plot = self._convert_amp_array_for_display(self.csv_spectrum)
            self.spectrum_ax.plot(self.csv_freqs, csv_plot, color="tab:orange", linewidth=1.2, label="CSV Avg")
            max_hz_candidates.append(float(self.csv_freqs[-1]))

        target_hz = self.target_hz.value()
        band_hz = self.band_hz.value()
        self.spectrum_ax.axvline(target_hz, color="tab:red", linestyle="--", linewidth=1.0)
        self.spectrum_ax.axvspan(target_hz - band_hz, target_hz + band_hz, color="tab:red", alpha=0.15)
        self.spectrum_ax.set_xlabel("Frequency [Hz]")
        self.spectrum_ax.set_ylabel(f"Amplitude [{self._amp_unit_label()}]")
        self.spectrum_ax.set_title("Live FFT Spectrum")
        max_hz = max(max_hz_candidates) if max_hz_candidates else 0.0
        self.spectrum_ax.set_xlim(0.0, max(8.0, min(max_hz, target_hz * 4.0 + 1.0)))
        self.spectrum_ax.grid(True, alpha=0.3)
        self.spectrum_ax.legend(loc="upper right")
        self.spectrum_canvas.draw_idle()

    def load_spectrum_from_csv(self) -> None:
        path = Path(self.csv_path_edit.text().strip())
        if not path:
            QMessageBox.warning(self, "CSV Spectrum", "CSVファイルを指定してください")
            return
        if not path.exists():
            QMessageBox.warning(self, "CSV Spectrum", f"ファイルが見つかりません: {path}")
            return

        try:
            df = pd.read_csv(path)
        except Exception as exc:
            QMessageBox.critical(self, "CSV Spectrum", f"CSV読み込みに失敗しました\n{exc}")
            return

        required = {"pc_ms", "ax", "ay", "az"}
        missing = required - set(df.columns)
        if missing:
            QMessageBox.warning(self, "CSV Spectrum", f"必要列が不足しています: {sorted(missing)}")
            return

        try:
            fs = estimate_fs(df["pc_ms"].to_numpy(dtype=float))
            axis = self.axis_combo.currentText()
            signal = select_signal_array(df, axis)
            freqs, avg_amp = average_spectrum(signal, fs)
            peak_hz, peak_amp = find_peak(freqs, avg_amp)

            band_mask = (
                (freqs >= self.target_hz.value() - self.band_hz.value())
                & (freqs <= self.target_hz.value() + self.band_hz.value())
            )
            if np.any(band_mask):
                band_freqs = freqs[band_mask]
                band_amp = avg_amp[band_mask]
                band_idx = int(np.argmax(band_amp))
                band_peak_hz = float(band_freqs[band_idx])
                band_peak_amp = float(band_amp[band_idx])
            else:
                band_peak_hz = float("nan")
                band_peak_amp = float("nan")
        except Exception as exc:
            QMessageBox.critical(self, "CSV Spectrum", f"スペクトル計算に失敗しました\n{exc}")
            return

        self.csv_freqs = freqs
        self.csv_spectrum = avg_amp
        self.csv_peak_hz = peak_hz
        self.csv_peak_amp = peak_amp
        self.csv_peak_band_hz = band_peak_hz
        self.csv_peak_band_amp = band_peak_amp

        self.csv_status.setText(f"CSV Spectrum: {path.name} / fs={fs:.2f}Hz / N={len(signal)}")
        peak_disp = self._convert_amp_for_display(peak_amp)
        band_peak_disp = self._convert_amp_for_display(band_peak_amp)
        self.peak_status.setText(
            f"Peak={peak_hz:.3f}Hz ({peak_disp:.3f} {self._amp_unit_label()}), "
            f"BandPeak={band_peak_hz:.3f}Hz ({band_peak_disp:.3f} {self._amp_unit_label()})"
        )
        self.append_log(f"CSV spectrum loaded: {path}")
        self.refresh_plots()

    def clear_csv_spectrum(self) -> None:
        self.csv_freqs = np.array([], dtype=float)
        self.csv_spectrum = np.array([], dtype=float)
        self.csv_peak_hz = float("nan")
        self.csv_peak_amp = float("nan")
        self.csv_peak_band_hz = float("nan")
        self.csv_peak_band_amp = float("nan")
        self.csv_status.setText("CSV Spectrum: --")
        self.peak_status.setText("Peak: --")
        self.append_log("CSV spectrum cleared")
        self.refresh_plots()

    def _refresh_peak_status(self) -> None:
        if not np.isfinite(self.csv_peak_hz) or not np.isfinite(self.csv_peak_amp):
            self.peak_status.setText("Peak: --")
            return
        peak_disp = self._convert_amp_for_display(self.csv_peak_amp)
        band_peak_disp = self._convert_amp_for_display(self.csv_peak_band_amp)
        self.peak_status.setText(
            f"Peak={self.csv_peak_hz:.3f}Hz ({peak_disp:.3f} {self._amp_unit_label()}), "
            f"BandPeak={self.csv_peak_band_hz:.3f}Hz ({band_peak_disp:.3f} {self._amp_unit_label()})"
        )

    def apply_manual_heatmap_range(self) -> None:
        x_min = self.x_min_spin.value()
        x_max = self.x_max_spin.value()
        y_min = self.y_min_spin.value()
        y_max = self.y_max_spin.value()
        if x_min >= x_max or y_min >= y_max:
            QMessageBox.warning(self, "Heatmap range", "x_min < x_max かつ y_min < y_max にしてください")
            return

        self.heatmap_manual_limits = (x_min, x_max, y_min, y_max)
        self.update_heatmap_plot()
        self.append_log(f"heatmap range set: x=({x_min:.2f},{x_max:.2f}) y=({y_min:.2f},{y_max:.2f})")

    def use_auto_heatmap_range(self) -> None:
        self.heatmap_manual_limits = None
        self.heatmap_view_limits = None
        self.update_heatmap_plot()
        self.append_log("heatmap range set: auto")

    def load_heatmap_csv(self) -> None:
        path = resolve_storage_path(
            self.heatmap_path_edit.text(),
            Path("data/processed") / "heatmap_samples.csv",
        )
        self.heatmap_path_edit.setText(str(path))
        if not path:
            QMessageBox.warning(self, "Heatmap", "Heatmap DataのCSV Pathを指定してください")
            return
        if not path.exists():
            QMessageBox.warning(self, "Heatmap", f"ファイルが見つかりません: {path}")
            return

        try:
            df = pd.read_csv(path)
        except Exception as exc:
            QMessageBox.critical(self, "Heatmap", f"CSV読み込みに失敗しました\n{exc}")
            return

        required = {"x_mm", "y_mm", "amplitude"}
        missing = required - set(df.columns)
        if missing:
            QMessageBox.warning(self, "Heatmap", f"必要列が不足しています: {sorted(missing)}")
            return

        loaded = 0
        for _, row in df.iterrows():
            try:
                x_val = round(float(row["x_mm"]), 2)
                y_val = round(float(row["y_mm"]), 2)
                amp = float(row["amplitude"])
            except (TypeError, ValueError):
                continue
            if not np.isfinite(amp):
                continue
            self.position_amplitudes[(x_val, y_val)].append(amp)
            loaded += 1

        if loaded == 0:
            QMessageBox.information(self, "Heatmap", "読み込める振幅データがありませんでした")
            return

        self.heatmap_view_limits = None
        self.update_heatmap_plot()
        self.append_log(f"heatmap data loaded: {loaded} samples from {path}")

    def _clear_heatmap_colorbar(self) -> None:
        if self.heatmap_cbar_ax is not None:
            self.heatmap_cbar_ax.cla()
        self.heatmap_colorbar = None

    def clear_heatmap_data(self) -> None:
        self.position_amplitudes.clear()
        self.heatmap_view_limits = None
        self.heatmap_manual_limits = None
        self.update_heatmap_plot()
        self.append_log("heatmap data cleared")

    def update_heatmap_plot(self) -> None:
        self.heatmap_ax.clear()

        if not self.position_amplitudes:
            self.heatmap_ax.text(0.5, 0.5, "No logged amplitudes yet", ha="center", va="center")
            self.heatmap_ax.set_axis_off()
            self._clear_heatmap_colorbar()
            self.heatmap_canvas.draw_idle()
            return

        mean_records = []
        for (x_mm, y_mm), values in self.position_amplitudes.items():
            if not values:
                continue
            mean_records.append({"x_mm": x_mm, "y_mm": y_mm, "amplitude": float(np.mean(values))})

        if not mean_records:
            self.heatmap_ax.text(0.5, 0.5, "No logged amplitudes yet", ha="center", va="center")
            self.heatmap_ax.set_axis_off()
            self._clear_heatmap_colorbar()
            self.heatmap_canvas.draw_idle()
            return

        df = pd.DataFrame(mean_records)
        self.heatmap_ax.set_axis_on()
        x_values = df["x_mm"].to_numpy(dtype=float)
        y_values = df["y_mm"].to_numpy(dtype=float)
        amp_values_raw = df["amplitude"].to_numpy(dtype=float)
        amp_values = self._convert_amp_array_for_display(amp_values_raw)

        image = self.heatmap_ax.scatter(
            x_values,
            y_values,
            c=amp_values,
            cmap="viridis",
            s=380,
            marker="s",
            edgecolors="black",
            linewidths=0.4,
        )

        if self.heatmap_manual_limits is not None:
            x0, x1, y0, y1 = self.heatmap_manual_limits
        else:
            if self.heatmap_view_limits is None:
                x_min = float(np.min(x_values))
                x_max = float(np.max(x_values))
                y_min = float(np.min(y_values))
                y_max = float(np.max(y_values))
                x_margin = 0.8 if x_max == x_min else max((x_max - x_min) * 0.08, 0.5)
                y_margin = 0.8 if y_max == y_min else max((y_max - y_min) * 0.08, 0.5)
                self.heatmap_view_limits = (
                    x_min - x_margin,
                    x_max + x_margin,
                    y_min - y_margin,
                    y_max + y_margin,
                )

            x0, x1, y0, y1 = self.heatmap_view_limits

        self.heatmap_ax.set_xlim(x0, x1)
        self.heatmap_ax.set_ylim(y0, y1)

        for x_mm, y_mm, amp in zip(x_values, y_values, amp_values):
            if np.isfinite(amp):
                self.heatmap_ax.text(x_mm, y_mm, f"{amp:.4f}", ha="center", va="center", color="white", fontsize=8)

        self.heatmap_ax.set_xlabel("x_mm")
        self.heatmap_ax.set_ylabel("y_mm")
        self.heatmap_ax.set_title(f"Mean amplitude near {self.target_hz.value():.2f} Hz")
        self.heatmap_ax.grid(True, alpha=0.2)

        if self.heatmap_colorbar is None:
            self._clear_heatmap_colorbar()
            self.heatmap_colorbar = self.heatmap_fig.colorbar(
                image,
                cax=self.heatmap_cbar_ax,
                label=f"Amplitude [{self._amp_unit_label()}]",
            )
        else:
            self.heatmap_colorbar.update_normal(image)
            self.heatmap_colorbar.set_label(f"Amplitude [{self._amp_unit_label()}]")

        self.heatmap_canvas.draw_idle()

    def _default_output_path(self, stem: str) -> Path:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = get_default_data_root() / "outputs"
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir / f"{stem}_{stamp}.png"

    def save_spectrum_png(self) -> None:
        default_path = self._default_output_path("spectrum")
        path, _ = QFileDialog.getSaveFileName(self, "Save spectrum image", str(default_path), "PNG (*.png)")
        if not path:
            return
        out = Path(path).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        self.spectrum_fig.savefig(out, dpi=150)
        self.append_log(f"saved spectrum image: {out}")

    def save_heatmap_png(self) -> None:
        default_path = self._default_output_path("heatmap")
        path, _ = QFileDialog.getSaveFileName(self, "Save heatmap image", str(default_path), "PNG (*.png)")
        if not path:
            return
        out = Path(path).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        self.heatmap_fig.savefig(out, dpi=150)
        self.append_log(f"saved heatmap image: {out}")

    def refresh_plots(self) -> None:
        self.update_spectrum_plot(self.last_freqs, self.last_spectrum)
        self.update_heatmap_plot()
        if np.isfinite(self.last_valid_amp):
            amp_view = self._convert_amp_for_display(self.last_valid_amp)
            axis = self.axis_combo.currentText()
            self.amp_status.setText(f"Amplitude: {amp_view:.3f} {self._amp_unit_label()} ({axis})")
        self._refresh_peak_status()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        if self.logging_enabled:
            self.stop_logging()
        self.disconnect_serial()
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
