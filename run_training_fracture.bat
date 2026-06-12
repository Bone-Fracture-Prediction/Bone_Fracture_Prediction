@echo off
cd /d "%~dp0"
call .venv310\Scripts\activate.bat
python training_fracture.py
