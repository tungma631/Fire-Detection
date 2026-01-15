@echo off
set PYTHON_EXE=D:\python10.9\python.exe

echo Using Python at: %PYTHON_EXE%

echo Starting training on GPU (Multi-threaded)...
echo Note: If "Pagefile too small" error returns, please close more apps or reduce batch size.

"%PYTHON_EXE%" train_fire.py --data custom_dataset.yaml --epochs 50 --imgsz 640 --device 0 --name fire-custom --batch 8

echo Training completed. Model should be in runs/detect/fire-custom/weights/best.pt
pause
