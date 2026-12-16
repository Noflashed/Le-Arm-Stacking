@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" simulation\stack.py --view
pause
