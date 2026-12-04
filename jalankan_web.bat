@echo off
rem Jalankan website deteksi SIBI di http://localhost:8000
cd /d "%~dp0"
".venv\Scripts\python.exe" serve_web.py %*
pause
