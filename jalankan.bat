@echo off
rem Jalankan deteksi SIBI dengan Python dari .venv
cd /d "%~dp0"
".venv\Scripts\python.exe" realtime.py %*
pause
     