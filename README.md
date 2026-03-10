# Vibrometer Analysis Workspace

Vibrometerの回転試験CSVからFFTで振幅指標を作り、重り位置 `(x_mm, y_mm)` に対する2Dヒートマップを生成する解析ワークスペースです。

## 1. セットアップ (uv)

```powershell
uv sync
```

## 2. 入力CSV形式

最低限、次の列を含むCSVを想定します。

- 時系列: `pc_ms`
- 加速度: `ax`, `ay`, `az`
- 条件値: `x_mm`, `y_mm`

> `x_mm`, `y_mm` は同一試験中で固定値でも、行ごとに同値で入っていればOKです。

## 3. 実行例

```powershell
uv run python scripts/fft_heatmap.py --input data/raw/run01.csv --output outputs/run01 --target-hz 2.83 --band-hz 0.4
```

## 4. リアルタイムSerial FFT

RXボードがUSBシリアルへ出すCSVストリームを直接受信して、ローリング窓でFFT振幅を表示します。

```powershell
uv run python scripts/serial_fft_live.py --port COM7 --baud 115200 --target-hz 2.83 --band-hz 0.4 --window-sec 4 --axis mag
```

重り位置をセットごとに記録したい場合:

```powershell
uv run python scripts/serial_fft_live.py --port COM7 --target-hz 2.83 --x-mm 12 --y-mm -8 --summary-csv data/processed/summary.csv
```

この `summary.csv` を蓄積すれば、`x_mm,y_mm,amplitude` のヒートマップ元データになります。

### PyQt GUIで接続/ロギング操作

シリアル接続、切断、ロギング開始、停止をGUIから操作したい場合:

```powershell
uv run python scripts/serial_fft_gui.py
```

GUIでできること:

- COMポート選択と `Connect/Disconnect`
- FFT設定 (`target-hz`, `band-hz`, `window`, `axis`) の変更
- ライブFFTスペクトル表示（ターゲット周波数帯をハイライト）
- 振幅表示を線形 / `dB re 10e-6 m/s^2` で切替可能
- `x_mm`, `y_mm` をGUIで自由に設定して `Start Logging/Stop Logging`
- ロギング中に各 `(x_mm, y_mm)` の振幅（target近傍）の平均値を集計
- GUI上で `(x_mm, y_mm)` 対応の平均振幅ヒートマップを表示（`Clear Heatmap` で初期化）
- ヒートマップ用サンプルCSV（既定: `data/processed/heatmap_samples.csv`）へ自動追記保存
- `Load Heatmap` で過去のヒートマップCSVを読み込み、後から表示・追記継続
- ヒートマップの `x/y` 表示レンジを手動設定 (`Apply XY Range`) / 自動設定 (`Auto XY Range`)
- 過去CSVを選択して平均スペクトルを重ね表示し、ピーク周波数・振幅を確認
- 現在の振幅・推定サンプリング周波数・ok/ngカウンタ表示
- `Save Spectrum PNG` / `Save Heatmap PNG` で画像出力

既定の保存先（exe配布時も同じ）:

- `C:\\Users\\<user>\\AppData\\Local\\VibrometerAnalysis\\data\\raw\\...`（生ログCSV）
- `C:\\Users\\<user>\\AppData\\Local\\VibrometerAnalysis\\data\\processed\\heatmap_samples.csv`
- `C:\\Users\\<user>\\AppData\\Local\\VibrometerAnalysis\\outputs\\...`（画像出力）

## 5. serial_fft_gui を EXE 化（Windows）

ローカルで簡単にビルドする場合:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_gui_exe.ps1 -Mode onedir
```

単一ファイル版:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_gui_exe.ps1 -Mode onefile
```

```powershell
uv sync --group dev
uv run pyinstaller --noconfirm --clean --windowed --name VibrometerSerialFFT scripts/serial_fft_gui.py
```

生成物:

- `dist/VibrometerSerialFFT/VibrometerSerialFFT.exe` を配布用として使用

単一ファイル化したい場合:

```powershell
uv run pyinstaller --noconfirm --clean --onefile --windowed --name VibrometerSerialFFT scripts/serial_fft_gui.py
```

この場合は `dist/VibrometerSerialFFT.exe` が生成されます。

## 6. GitHub Release へEXEを配置

- `build/`, `dist/`, `*.spec` はGit管理しません
- タグ `v*` を push するか、Actions の `Build Windows EXE Release` を手動実行すると
  - Windows用 `VibrometerSerialFFT-<tag>-windows.exe` を自動ビルド
  - GitHub Release に自動添付

## 7. 出力

- `outputs/<name>/fft_summary.csv`
  - `x_mm,y_mm,amplitude,target_hz`
- `outputs/<name>/heatmap.png`

## 8. 備考

- サンプリング周波数は `pc_ms` から推定します。
- 解析信号は `sqrt(ax^2 + ay^2 + az^2)` を使用します。
- FFT前に平均除去とHann窓を適用します。
