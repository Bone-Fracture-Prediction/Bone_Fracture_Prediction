Set-Location $PSScriptRoot
Write-Host "Using .venv310 (Python 3.10 + TensorFlow)..." -ForegroundColor Cyan
& ".\.venv310\Scripts\python.exe" mainGUI.py
