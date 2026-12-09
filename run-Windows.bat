@echo off
cd /d "%~dp0"
python score_prediction.py
if errorlevel 1 pause
