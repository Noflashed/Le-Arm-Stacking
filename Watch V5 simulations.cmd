@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" simulation\demo_v5.py
if errorlevel 1 pause
