@echo off
set PYTHON_EXE=D:\python10.9\python.exe

echo Starting Fire Detection System...

echo Starting Backend (API)...
start "Fire Backend" cmd /k "%PYTHON_EXE% api_fire_detection.py"

echo Starting Frontend (Interface)...
cd Interface
start "Fire Frontend" cmd /k "npm run dev"

echo System started!
echo Backend: http://localhost:8000
echo Frontend: http://localhost:5173 (usually)
pause
