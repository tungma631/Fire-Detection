"""
FastAPI Real-time Camera Fire Detection API
Supports WebSocket streaming and REST endpoints for camera detection
"""
import asyncio
import base64
import io
import time
from pathlib import Path
from typing import Optional, Dict, Any, List
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Query
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

try:
    from ultralytics import YOLO
except ImportError as exc:
    raise SystemExit("ultralytics required. Install: pip install ultralytics opencv-python") from exc

import uvicorn


# Configuration
MODEL_PATH = "runs/detect/fire-yolov8n8/weights/best.pt"
CONFIDENCE_THRESHOLD = 0.5
CLASS_NAMES = {0: "fire", 1: "smoke", 2: "normal"}

# Initialize FastAPI
app = FastAPI(
    title="Fire Detection Camera API",
    description="Real-time fire detection from camera streams",
    version="1.0.0"
)

# Enable CORS for web clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
model: Optional[YOLO] = None
active_cameras: Dict[str, cv2.VideoCapture] = {}
executor = ThreadPoolExecutor(max_workers=4)


class CameraInfo(BaseModel):
    """Camera information"""
    camera_id: int
    name: str
    available: bool
    width: Optional[int] = None
    height: Optional[int] = None
    fps: Optional[float] = None


class DetectionResult(BaseModel):
    """Detection result"""
    class_id: int
    class_name: str
    confidence: float
    bbox: List[float]


class FrameDetectionResponse(BaseModel):
    """Frame detection response"""
    timestamp: float
    frame_number: int
    detections: List[DetectionResult]
    has_fire: bool
    has_smoke: bool
    is_safe: bool
    fps: Optional[float] = None


@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    global model
    model_path = Path(MODEL_PATH)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    model = YOLO(str(model_path))
    print(f"✅ Model loaded: {MODEL_PATH}")


@app.on_event("shutdown")
async def shutdown_event():
    """Release cameras on shutdown"""
    for cam_id, cap in active_cameras.items():
        if cap.isOpened():
            cap.release()
    print("🛑 All cameras released")


@app.get("/")
async def root():
    """API root"""
    return {
        "message": "Fire Detection Camera API",
        "endpoints": {
            "list_cameras": "/cameras/list",
            "camera_info": "/cameras/{camera_id}",
            "stream_mjpeg": "/stream/{camera_id}",
            "websocket": "/ws/{camera_id}",
            "detect_frame": "/detect/frame/{camera_id}"
        }
    }


@app.get("/cameras/list", response_model=List[CameraInfo])
async def list_cameras(max_test: int = Query(5, ge=1, le=10)):
    """List available cameras"""
    cameras = []
    
    for i in range(max_test):
        cap = cv2.VideoCapture(i)
        available = False
        width, height, fps = None, None, None
        
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available = True
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)
        
        cap.release()
        
        cameras.append(CameraInfo(
            camera_id=i,
            name=f"Camera {i}",
            available=available,
            width=width,
            height=height,
            fps=fps
        ))
    
    return cameras


@app.get("/cameras/{camera_id}", response_model=CameraInfo)
async def get_camera_info(camera_id: int):
    """Get specific camera info"""
    cap = cv2.VideoCapture(camera_id)
    
    if not cap.isOpened():
        raise HTTPException(status_code=404, detail=f"Camera {camera_id} not available")
    
    ret, _ = cap.read()
    if not ret:
        cap.release()
        raise HTTPException(status_code=404, detail=f"Camera {camera_id} cannot read frames")
    
    info = CameraInfo(
        camera_id=camera_id,
        name=f"Camera {camera_id}",
        available=True,
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        fps=cap.get(cv2.CAP_PROP_FPS)
    )
    
    cap.release()
    return info


def process_frame(frame: np.ndarray, conf_threshold: float) -> tuple:
    """Process frame and return detections + annotated frame"""
    results = model.predict(source=frame, conf=conf_threshold, verbose=False)[0]
    
    detections = []
    has_fire = False
    has_smoke = False
    
    # Draw detections on frame
    annotated_frame = frame.copy()
    
    if results.boxes is not None and len(results.boxes) > 0:
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            
            class_name = CLASS_NAMES.get(class_id, "unknown")
            
            detections.append(DetectionResult(
                class_id=class_id,
                class_name=class_name,
                confidence=confidence,
                bbox=[float(x1), float(y1), float(x2), float(y2)]
            ))
            
            if class_id == 0:
                has_fire = True
                color = (0, 0, 255)  # Red
            elif class_id == 1:
                has_smoke = True
                color = (128, 128, 128)  # Gray
            else:
                color = (0, 255, 0)  # Green
            
            # Draw box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated_frame, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
            cv2.putText(annotated_frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    is_safe = not (has_fire or has_smoke)
    
    return annotated_frame, detections, has_fire, has_smoke, is_safe


@app.get("/stream/{camera_id}")
async def stream_camera(
    camera_id: int,
    confidence: float = Query(CONFIDENCE_THRESHOLD, ge=0.0, le=1.0)
):
    """Stream camera with detections as MJPEG"""
    cap = cv2.VideoCapture(camera_id)
    
    if not cap.isOpened():
        raise HTTPException(status_code=404, detail=f"Camera {camera_id} not available")
    
    def generate():
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                annotated_frame, _, _, _, _ = process_frame(frame, confidence)
                
                # Encode as JPEG
                _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                frame_bytes = buffer.tobytes()
                
                # Yield as MJPEG
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                
                time.sleep(0.03)  # ~30 FPS
        
        finally:
            cap.release()
    
    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.websocket("/ws/{camera_id}")
async def websocket_endpoint(
    websocket: WebSocket,
    camera_id: int,
    confidence: float = Query(CONFIDENCE_THRESHOLD, ge=0.0, le=1.0)
):
    """WebSocket endpoint for real-time detection"""
    await websocket.accept()
    
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        await websocket.send_json({"error": f"Camera {camera_id} not available"})
        await websocket.close()
        return
    
    frame_count = 0
    fps_start = time.time()
    fps = 0.0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                await websocket.send_json({"error": "Failed to read frame"})
                break
            
            # Process frame
            annotated_frame, detections, has_fire, has_smoke, is_safe = process_frame(frame, confidence)
            
            # Calculate FPS
            frame_count += 1
            if frame_count % 30 == 0:
                fps = 30 / (time.time() - fps_start)
                fps_start = time.time()
            
            # Encode frame as base64
            _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            frame_base64 = base64.b64encode(buffer).decode('utf-8')
            
            # Send data
            response = FrameDetectionResponse(
                timestamp=time.time(),
                frame_number=frame_count,
                detections=detections,
                has_fire=has_fire,
                has_smoke=has_smoke,
                is_safe=is_safe,
                fps=fps
            )
            
            await websocket.send_json({
                "frame": frame_base64,
                "detection": response.dict()
            })
            
            await asyncio.sleep(0.03)  # ~30 FPS
    
    except WebSocketDisconnect:
        print(f"WebSocket disconnected for camera {camera_id}")
    finally:
        cap.release()


@app.get("/detect/frame/{camera_id}", response_model=FrameDetectionResponse)
async def detect_single_frame(
    camera_id: int,
    confidence: float = Query(CONFIDENCE_THRESHOLD, ge=0.0, le=1.0)
):
    """Capture and detect single frame from camera"""
    cap = cv2.VideoCapture(camera_id)
    
    if not cap.isOpened():
        raise HTTPException(status_code=404, detail=f"Camera {camera_id} not available")
    
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        raise HTTPException(status_code=500, detail="Failed to capture frame")
    
    # Process frame
    _, detections, has_fire, has_smoke, is_safe = process_frame(frame, confidence)
    
    return FrameDetectionResponse(
        timestamp=time.time(),
        frame_number=1,
        detections=detections,
        has_fire=has_fire,
        has_smoke=has_smoke,
        is_safe=is_safe
    )


if __name__ == "__main__":
    print("🔥 Starting Fire Detection Camera API...")
    print(f"📦 Model: {MODEL_PATH}")
    print(f"🌐 API: http://localhost:8000")
    print(f"📖 Docs: http://localhost:8000/docs")
    print(f"📹 Stream example: http://localhost:8000/stream/0")
    
    uvicorn.run(
        "api_camera_fire_detection:app",
        host="0.0.0.0",
        port=8000,
        reload=False
    )
