@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" simulation\live_ppo.py
if errorlevel 1 pause
