# Camera Fire Detection - Usage Guide

## 2 Cách Sử Dụng

### 1. Standalone Camera App (Python Desktop)

Chạy trực tiếp với OpenCV, hiển thị cửa sổ camera real-time.

#### Cài đặt
```powershell
py -3.10 -m pip install opencv-python
```

#### Liệt kê cameras có sẵn
```powershell
py -3.10 camera_fire_detection.py --list-cameras
```

Output ví dụ:
```
🔍 Detecting available cameras...
  ✅ Camera 0 - Available (webcam built-in)
  ✅ Camera 1 - Available (USB camera)
  ❌ Camera 2 - Not available

💡 Use --source <camera_id> to select a camera
```

#### Chạy với camera mặc định (ID 0 - webcam laptop)
```powershell
py -3.10 camera_fire_detection.py --model runs/detect/fire-yolov8n8/weights/best.pt --source 0 --conf 0.5
```

#### Chạy với camera USB (ID 1)
```powershell
py -3.10 camera_fire_detection.py --source 1 --conf 0.5
```

#### Chạy với IP camera / RTSP stream
```powershell
py -3.10 camera_fire_detection.py --source "rtsp://192.168.1.100:554/stream" --conf 0.5
```

#### Keyboard Controls
- `Q` hoặc `ESC` - Thoát
- `SPACE` - Bật/tắt cảnh báo
- `S` - Chụp màn hình

---

### 2. API Camera Service (FastAPI Web Server)

Chạy API server để truy cập camera qua HTTP/WebSocket từ web/mobile app.

#### Cài đặt
```powershell
py -3.10 -m pip install opencv-python websockets
```

#### Chạy API Server
```powershell
py -3.10 api_camera_fire_detection.py
```

Server chạy tại: http://localhost:8000

---

## API Endpoints

### 1. Liệt kê cameras
**GET** `/cameras/list`

```powershell
Invoke-RestMethod "http://localhost:8000/cameras/list"
```

Response:
```json
[
  {
    "camera_id": 0,
    "name": "Camera 0",
    "available": true,
    "width": 1280,
    "height": 720,
    "fps": 30.0
  },
  {
    "camera_id": 1,
    "name": "Camera 1",
    "available": true,
    "width": 640,
    "height": 480,
    "fps": 30.0
  }
]
```

### 2. Thông tin camera cụ thể
**GET** `/cameras/{camera_id}`

```powershell
Invoke-RestMethod "http://localhost:8000/cameras/0"
```

### 3. Stream MJPEG (hiển thị trong browser)
**GET** `/stream/{camera_id}?confidence=0.5`

Mở trình duyệt:
```
http://localhost:8000/stream/0
```

Hoặc nhúng trong HTML:
```html
<img src="http://localhost:8000/stream/0?confidence=0.5" />
```

### 4. WebSocket Real-time (cho web app)
**WebSocket** `/ws/{camera_id}?confidence=0.5`

JavaScript example:
```javascript
const ws = new WebSocket('ws://localhost:8000/ws/0?confidence=0.5');

ws.onmessage = (event) => {
  const data = JSON.parse(event.data);
  
  // Display frame (base64 encoded)
  document.getElementById('camera').src = 'data:image/jpeg;base64,' + data.frame;
  
  // Check detections
  const detection = data.detection;
  console.log('Fire detected:', detection.has_fire);
  console.log('Smoke detected:', detection.has_smoke);
  console.log('FPS:', detection.fps);
  
  // Alert if danger
  if (detection.has_fire || detection.has_smoke) {
    alert('⚠️ DANGER DETECTED!');
  }
};
```

### 5. Detect single frame
**GET** `/detect/frame/{camera_id}?confidence=0.5`

```powershell
$result = Invoke-RestMethod "http://localhost:8000/detect/frame/0?confidence=0.5"
$result
```

Response:
```json
{
  "timestamp": 1701936000.123,
  "frame_number": 1,
  "detections": [
    {
      "class_id": 0,
      "class_name": "fire",
      "confidence": 0.87,
      "bbox": [120.5, 200.3, 350.2, 450.8]
    }
  ],
  "has_fire": true,
  "has_smoke": false,
  "is_safe": false,
  "fps": 28.5
}
```

---

## Lựa Chọn Camera Source

### Camera ID (số nguyên)
- `0` - Webcam built-in (mặc định)
- `1` - USB camera thứ nhất
- `2` - USB camera thứ hai
- ...

### RTSP Stream (IP camera)
```powershell
--source "rtsp://username:password@192.168.1.100:554/stream"
```

### RTMP Stream
```powershell
--source "rtmp://server.com/live/stream"
```

### HTTP Stream (MJPEG)
```powershell
--source "http://192.168.1.100:8080/video"
```

### Video file (test)
```powershell
--source "C:/path/to/video.mp4"
```

---

## Tùy Chỉnh

### Thay đổi model
```python
# Trong api_camera_fire_detection.py hoặc camera_fire_detection.py
MODEL_PATH = "runs/detect/fire-yolov8n8/weights/best.pt"
```

### Thay đổi confidence threshold
```powershell
--conf 0.7  # Cao hơn = ít false positive, nhưng có thể miss detection
```

### Thay đổi resolution
```powershell
--width 1920 --height 1080
```

### Giới hạn FPS
```powershell
--fps 15  # Giảm để tiết kiệm CPU
```

---

## Web Dashboard Example

Tạo file `index.html`:

```html
<!DOCTYPE html>
<html>
<head>
    <title>Fire Detection Dashboard</title>
    <style>
        body { font-family: Arial; background: #1a1a1a; color: white; }
        #camera { max-width: 100%; border: 2px solid #333; }
        .alert { background: red; padding: 20px; display: none; }
        .stats { margin: 20px 0; }
    </style>
</head>
<body>
    <h1>🔥 Fire Detection Camera</h1>
    
    <div class="alert" id="alert">⚠️ FIRE/SMOKE DETECTED!</div>
    
    <div>
        <label>Select Camera:</label>
        <select id="camera-select" onchange="switchCamera()">
            <option value="0">Camera 0 (Built-in)</option>
            <option value="1">Camera 1 (USB)</option>
        </select>
        
        <label>Confidence:</label>
        <input type="range" id="conf-slider" min="0" max="100" value="50" 
               onchange="updateConf()" />
        <span id="conf-value">0.5</span>
    </div>
    
    <div class="stats" id="stats"></div>
    
    <img id="camera" src="http://localhost:8000/stream/0" />
    
    <script>
        let currentCamera = 0;
        let confidence = 0.5;
        
        function switchCamera() {
            currentCamera = document.getElementById('camera-select').value;
            updateStream();
        }
        
        function updateConf() {
            const slider = document.getElementById('conf-slider');
            confidence = slider.value / 100;
            document.getElementById('conf-value').innerText = confidence.toFixed(2);
            updateStream();
        }
        
        function updateStream() {
            const img = document.getElementById('camera');
            img.src = `http://localhost:8000/stream/${currentCamera}?confidence=${confidence}&t=${Date.now()}`;
        }
        
        // Connect to WebSocket for detection data
        function connectWebSocket() {
            const ws = new WebSocket(`ws://localhost:8000/ws/${currentCamera}?confidence=${confidence}`);
            
            ws.onmessage = (event) => {
                const data = JSON.parse(event.data);
                const det = data.detection;
                
                // Update stats
                document.getElementById('stats').innerHTML = `
                    FPS: ${det.fps?.toFixed(1) || 'N/A'} | 
                    Detections: ${det.detections.length} | 
                    Fire: ${det.has_fire ? '🔥 YES' : 'No'} | 
                    Smoke: ${det.has_smoke ? '💨 YES' : 'No'}
                `;
                
                // Show alert
                const alert = document.getElementById('alert');
                if (det.has_fire || det.has_smoke) {
                    alert.style.display = 'block';
                } else {
                    alert.style.display = 'none';
                }
            };
            
            ws.onerror = () => setTimeout(connectWebSocket, 5000);
        }
        
        connectWebSocket();
    </script>
</body>
</html>
```

Mở `index.html` trong browser để xem dashboard.

---

## Troubleshooting

### Camera không mở được
- Kiểm tra camera đang được dùng bởi app khác
- Thử camera ID khác (0, 1, 2...)
- Chạy `--list-cameras` để xem camera nào available

### FPS thấp
- Giảm resolution: `--width 640 --height 480`
- Giảm confidence: `--conf 0.3`
- Đóng các app khác đang dùng GPU

### Model không tìm thấy
- Kiểm tra đường dẫn: `runs/detect/fire-yolov8n8/weights/best.pt`
- Hoặc chỉ định đường dẫn đầy đủ: `--model "C:/full/path/to/best.pt"`
