@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" simulation\studio.py
if errorlevel 1 pause
