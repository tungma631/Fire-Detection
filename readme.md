# 🔥 Fire Detection System - YOLOv8

Hệ thống nhận diện lửa và khói thời gian thực sử dụng YOLOv8, FastAPI và React.

## 📋 Tổng quan

Ứng dụng AI nhận diện lửa và khói trong thời gian thực từ nhiều nguồn:
- 📷 **Camera** - Streaming realtime từ webcam/IP camera
- 🎥 **Video** - Phát hiện trong video files, URL, YouTube, RTSP streams
- 🖼️ **Ảnh** - Phân tích ảnh đơn lẻ hoặc hàng loạt

### Tính năng chính

✨ **Backend (FastAPI + YOLOv8)**
- REST API cho image/video/folder detection
- WebSocket streaming cho camera và video realtime
- Hỗ trợ YouTube URL (tự động download với yt-dlp)
- CORS enabled cho web frontend
- Tự động vẽ bounding box và labels
- Export video đã annotate

✨ **Frontend (React + Vite + TailwindCSS)**
- Giao diện dark mode hiện đại
- Real-time video/camera streaming với canvas
- Progress tracking và statistics
- Upload files hoặc nhập path/URL
- Responsive design
- Alert system khi phát hiện lửa/khói

✨ **Model**
- YOLOv8n (nano) - tối ưu cho real-time
- 3 classes: Fire (0), Smoke (1), Normal (2)
- Trained 100 epochs với augmentation
- mAP: 0.871, Precision: 0.868, Recall: 0.788

## 🚀 Cài đặt

### Yêu cầu hệ thống

- Python 3.10+
- Node.js 16+
- CUDA 12.1+ (optional, cho GPU acceleration)
- RTX 3050 Ti hoặc GPU tương đương (recommended)

### 1. Clone repository

```bash
cd datasets
```

### 2. Cài đặt Backend

```bash
# Cài đặt Python dependencies
pip install ultralytics fastapi uvicorn python-multipart opencv-python yt-dlp

# Hoặc với GPU support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 3. Cài đặt Frontend

```bash
cd Interface
npm install
```

## 📂 Cấu trúc thư mục

```
datasets/
├── api_fire_detection.py          # Main API: Image/Video/WebSocket
├── api_camera_fire_detection.py   # Camera API: WebSocket/MJPEG
├── train_fire.py                  # Training script
├── fire.yaml                      # Dataset config
├── camera_fire_detection.py       # Standalone camera app
├── video_fire_detection.py        # Standalone video processor
├── images/                        # Dataset images
│   ├── train/                     # 2800 training images
│   └── val/                       # 700 validation images
├── labels/                        # YOLO labels
│   ├── train/
│   └── val/
├── runs/detect/fire-yolov8n8/     # Training results
│   └── weights/
│       └── best.pt                # Trained model
├── output_videos/                 # Processed videos
├── Interface/                     # React frontend
│   ├── src/
│   │   ├── components/
│   │   │   ├── ImageDetection/
│   │   │   ├── VideoDetection/
│   │   │   ├── CameraDetection/
│   │   │   ├── Layout/
│   │   │   └── common/
│   │   ├── pages/
│   │   ├── services/
│   │   └── App.jsx
│   ├── package.json
│   └── vite.config.js
├── readme.md                      # Tài liệu này
├── API_USAGE.md                   # API documentation
└── CAMERA_USAGE.md                # Camera usage guide
```

## 🎯 Sử dụng

### 1. Khởi động Backend API

```bash
# Main API (Image/Video/WebSocket)
python api_fire_detection.py

# Hoặc Camera API
python api_camera_fire_detection.py
```

API sẽ chạy tại: `http://localhost:8000`
- 📖 Docs: http://localhost:8000/docs
- 🔍 ReDoc: http://localhost:8000/redoc

### 2. Khởi động Frontend

```bash
cd Interface
npm run dev
```

Frontend sẽ chạy tại: `http://localhost:3000`

### 3. Sử dụng qua giao diện Web

#### 📸 Image Detection
1. Chọn tab "Image Detection"
2. Upload ảnh hoặc nhập folder path
3. Điều chỉnh confidence threshold
4. Click "Detect"

#### 🎥 Video Detection (Realtime)
1. Chọn tab "Video Detection"
2. Nhập path hoặc URL:
   - Local: `C:/path/to/video.mp4`
   - YouTube: `https://www.youtube.com/watch?v=VIDEO_ID`
   - RTSP: `rtsp://192.168.1.100:554/stream`
3. Click "Start Detection"
4. Xem video phát trực tiếp với bounding box

#### 📷 Camera Detection (Realtime)
1. Chọn tab "Camera Detection"
2. Chọn camera từ danh sách
3. Click "Start Stream"
4. Xem detection realtime với WebSocket

### 4. Sử dụng API trực tiếp

#### Detect Image
```bash
curl -X GET "http://localhost:8000/detect/image?path=C:/image.jpg&confidence=0.5"
```

#### Detect Video (Realtime WebSocket)
```javascript
const ws = new WebSocket('ws://localhost:8000/ws/video');
ws.onopen = () => {
  ws.send(JSON.stringify({
    path: 'https://www.youtube.com/watch?v=VIDEO_ID',
    confidence: 0.5
  }));
};
ws.onmessage = (event) => {
  const data = JSON.parse(event.data);
  console.log(data.frame); // Base64 encoded frame
};
```

#### Camera Stream
```javascript
const ws = new WebSocket('ws://localhost:8000/ws/0');
ws.onmessage = (event) => {
  const data = JSON.parse(event.data);
  // data.frame: base64 image with detections
  // data.has_fire, data.has_smoke
};
```

## 🏋️ Training

### Dataset

- **Total:** 3500 images (2800 train / 700 val)
- **Classes:** Fire (0), Smoke (1), Normal (2)
- **Format:** YOLO format (normalized coordinates)

### Training Parameters

```python
model = YOLO('yolo11n.pt')
results = model.train(
    data='fire.yaml',
    epochs=100,
    batch=8,
    imgsz=640,
    optimizer='AdamW',
    lr0=0.001,
    lrf=0.0001,
    mosaic=1.0,
    mixup=0.15,
    copy_paste=0.3,
    device=0  # GPU
)
```

### Kết quả Training

- **mAP50:** 0.871
- **Precision:** 0.868
- **Recall:** 0.788
- **Training time:** ~45 phút (RTX 3050 Ti)

### Retrain Model

```bash
python train_fire.py --epochs 100 --batch 8 --device 0
```

## 📡 API Endpoints

### Main API (`api_fire_detection.py`)

| Endpoint | Method | Mô tả |
|----------|--------|-------|
| `/detect/image` | GET | Detect trong 1 ảnh |
| `/detect/folder` | GET | Detect trong folder |
| `/detect/video` | GET | Detect trong video (path/URL) |
| `/detect/upload-image` | POST | Upload ảnh để detect |
| `/detect/upload-video` | POST | Upload video để detect |
| `/ws/video` | WebSocket | Real-time video streaming |
| `/download/image` | GET | Download ảnh đã annotate |
| `/download/video` | GET | Download video đã annotate |

### Camera API (`api_camera_fire_detection.py`)

| Endpoint | Method | Mô tả |
|----------|--------|-------|
| `/cameras/list` | GET | List available cameras |
| `/cameras/{id}` | GET | Camera info |
| `/stream/{id}` | GET | MJPEG stream |
| `/ws/{id}` | WebSocket | WebSocket stream |

## 🔧 Configuration

### Backend Config

```python
# api_fire_detection.py
MODEL_PATH = "runs/detect/fire-yolov8n8/weights/best.pt"
CONFIDENCE_THRESHOLD = 0.5
CLASS_NAMES = {0: "fire", 1: "smoke", 2: "normal"}
```

### Frontend Config

```javascript
// Interface/src/services/api.js
const API_URL = 'http://localhost:8000';
const WS_URL = 'ws://localhost:8000';
```

### Dataset Config

```yaml
# fire.yaml
train: images/train
val: images/val
nc: 3
names:
  0: fire
  1: smoke
  2: normal
```

## 🎨 Frontend Components

### Core Components

- **ImageDetection** - Upload/path input, batch processing
- **VideoDetection** - Realtime streaming với canvas, progress tracking
- **CameraDetection** - WebSocket camera feed, auto-reconnect
- **Layout** - Navigation, routing
- **Common** - StatCard, AlertBanner, LoadingSpinner, DetectionBadge

### Styling

- **TailwindCSS** - Utility-first CSS
- **Custom theme** - Fire colors: #DC2626, #EF4444, #F87171
- **Dark mode** - Default dark background

## 🐛 Troubleshooting

### CORS Error
```bash
# Đã enable CORS middleware trong cả 2 API
# Origin: * (allow all)
```

### WebSocket Connection Failed
```javascript
// Check API đang chạy
// http://localhost:8000/docs

// Check frontend proxy
// vite.config.js: proxy: { '/ws': 'ws://localhost:8000' }
```

### YouTube Download Failed
```bash
# Cài yt-dlp
pip install yt-dlp

# Check video accessibility
yt-dlp --list-formats URL
```

### Model Not Found
```bash
# Check model path
ls runs/detect/fire-yolov8n8/weights/best.pt

# Retrain if needed
python train_fire.py
```

### GPU Not Available
```bash
# Check CUDA
python -c "import torch; print(torch.cuda.is_available())"

# Install PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## 📊 Performance

### Inference Speed
- **GPU (RTX 3050 Ti):** ~30 FPS (640x640)
- **CPU (i7-11800H):** ~8 FPS

### Accuracy
- **Fire detection:** 87.1% mAP
- **Smoke detection:** 85.3% mAP
- **False positives:** <5%

## 🔐 Security

- ⚠️ API không có authentication (development only)
- 🔒 Không lưu trữ video/ảnh permanently
- 🧹 Tự động cleanup temp files
- 🚫 Validate file types và extensions

## 📝 License

Educational project - Free to use and modify

## 👥 Contributors

- Dataset: Roboflow Fire Detection
- Model: Ultralytics YOLOv8
- Framework: FastAPI + React

## 📧 Support

- GitHub Issues: [Your repo URL]
- Email: [Your email]
- Docs: http://localhost:8000/docs

## 🚀 Future Improvements

- [ ] Authentication & user management
- [ ] Database integration (PostgreSQL)
- [ ] Multi-camera dashboard
- [ ] Email/SMS alerts
- [ ] Cloud deployment (AWS/Azure)
- [ ] Mobile app (React Native)
- [ ] Model quantization (TensorRT)
- [ ] Edge deployment (Jetson Nano)

## 📚 References

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [FastAPI](https://fastapi.tiangolo.com/)
- [React](https://react.dev/)
- [TailwindCSS](https://tailwindcss.com/)
- [yt-dlp](https://github.com/yt-dlp/yt-dlp)

---

**⚡ Built with ❤️ using YOLOv8, FastAPI and React**
#   F i r e - D e t e c t  
 