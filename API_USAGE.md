# Fire Detection API - Quick Start Guide

## Cài đặt dependencies

```powershell
py -3.10 -m pip install fastapi uvicorn
```

## Chạy API Server

```powershell
py -3.10 api_fire_detection.py
```

Server sẽ chạy tại: http://localhost:8000

## Sử dụng API

### 1. Kiểm tra API (Web Browser)
- Mở: http://localhost:8000/docs (Swagger UI - interactive docs)
- Hoặc: http://localhost:8000 (API info)

### 2. Nhận diện 1 ảnh

**PowerShell:**
```powershell
# Ví dụ
$response = Invoke-RestMethod -Uri "http://localhost:8000/detect/image?path=C:\Users\ASUS\Downloads\datasets\images\val\000017_jpg.rf.4782338d3922c776f98fb4139d3a753f.jpg&confidence=0.5" -Method Get
$response | ConvertTo-Json -Depth 5
```

**Python:**
```python
import requests

response = requests.get(
    "http://localhost:8000/detect/image",
    params={
        "path": "C:/Users/ASUS/Downloads/datasets/images/val/test.jpg",
        "confidence": 0.5
    }
)
print(response.json())
```

**Response format:**
```json
{
  "image_path": "path/to/image.jpg",
  "detections": [
    {
      "class_id": 0,
      "class_name": "fire",
      "confidence": 0.87,
      "bbox": [100.5, 200.3, 350.2, 450.8]
    }
  ],
  "has_fire": true,
  "has_smoke": false,
  "is_safe": false,
  "total_detections": 1
}
```

### 3. Nhận diện cả folder

**PowerShell:**
```powershell
$response = Invoke-RestMethod -Uri "http://localhost:8000/detect/folder?path=C:\Users\ASUS\Downloads\datasets\images\val&confidence=0.5&extensions=jpg,png" -Method Get
$response.summary
```

**Python:**
```python
import requests

response = requests.get(
    "http://localhost:8000/detect/folder",
    params={
        "path": "C:/Users/ASUS/Downloads/datasets/images/val",
        "confidence": 0.5,
        "extensions": "jpg,png"
    }
)
result = response.json()
print(f"Processed {result['processed_images']} images")
print(f"Fire detected in {result['summary']['images_with_fire']} images")
```

**Response format:**
```json
{
  "folder_path": "path/to/folder",
  "total_images": 100,
  "processed_images": 100,
  "results": [
    {
      "image_path": "...",
      "detections": [...],
      "has_fire": true,
      "has_smoke": false,
      "is_safe": false,
      "total_detections": 2
    }
  ],
  "summary": {
    "images_with_fire": 15,
    "images_with_smoke": 23,
    "safe_images": 62,
    "total_detections": 145,
    "average_detections_per_image": 1.45
  }
}
```

## Tùy chỉnh

### Thay đổi model path
Mở `api_fire_detection.py`, sửa dòng:
```python
MODEL_PATH = "runs/detect/fire-yolov8n8/weights/best.pt"
```

### Thay đổi confidence threshold mặc định
```python
CONFIDENCE_THRESHOLD = 0.5  # Thay đổi giá trị này
```

### Chạy trên port khác
```python
uvicorn.run(..., port=8080)  # Thay vì 8000
```

## Endpoints

- `GET /` - API info
- `GET /health` - Health check
- `GET /detect/image?path=<path>&confidence=<0-1>` - Detect single image
- `GET /detect/folder?path=<path>&confidence=<0-1>&extensions=jpg,png` - Detect folder

## Class IDs
- 0: fire (lửa)
- 1: smoke (khói)
- 2: normal (bình thường)
