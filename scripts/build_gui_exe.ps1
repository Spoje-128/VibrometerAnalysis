param(
    [ValidateSet('onedir', 'onefile')]
    [string]$Mode = 'onedir'
)

$ErrorActionPreference = 'Stop'

$root = Resolve-Path (Join-Path $PSScriptRoot '..')
Set-Location $root

$args = @(
    'run', 'pyinstaller',
    '--noconfirm',
    '--clean',
    '--windowed',
    '--name', 'VibrometerSerialFFT'
)

if ($Mode -eq 'onefile') {
    $args += '--onefile'
}

$args += 'scripts/serial_fft_gui.py'

Write-Host "Building mode: $Mode"
uv @args

if ($Mode -eq 'onefile') {
    Write-Host 'Output: dist/VibrometerSerialFFT.exe'
} else {
    Write-Host 'Output: dist/VibrometerSerialFFT/VibrometerSerialFFT.exe'
}
