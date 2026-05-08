@echo off
cd /d "D:\New Folder(2)\backend"
set PYTHONUNBUFFERED=1
python -m uvicorn app.main:app --host 0.0.0.0 --port 8001 > "%TEMP%\neurox_backend.log" 2>&1
