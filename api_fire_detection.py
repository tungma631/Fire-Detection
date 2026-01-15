"""
Fire Detection API using FastAPI and YOLOv8
Supports single image, batch folder, and video detection
"""
import os
import time
import tempfile
import asyncio
import base64
import io
from pathlib import Path
from typing import List, Optional, Dict, Any
import uvicorn
from fastapi import FastAPI, HTTPException, Query, UploadFile, File, BackgroundTasks, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel, Field
import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError as exc:
    raise SystemExit("ultralytics required. Install: pip install ultralytics") from exc


# Configuration
MODEL_PATH = "runs/detect/fire-custom3/weights/best.pt"
CONFIDENCE_THRESHOLD = 0.5
CLASS_NAMES = {0: "fire", 1: "smoke", 2: "normal"}

# Initialize FastAPI
app = FastAPI(
    title="Fire Detection API",
    description="Detect fire and smoke in images using YOLOv8",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model instance
model: Optional[YOLO] = None


class DetectionResult(BaseModel):
    """Single detection result"""
    class_id: int = Field(description="Class ID (0=fire, 1=smoke, 2=normal)")
    class_name: str = Field(description="Class name")
    confidence: float = Field(description="Detection confidence score")
    bbox: List[float] = Field(description="Bounding box [x1, y1, x2, y2]")


class ImageDetectionResponse(BaseModel):
    """Response for single image detection"""
    image_path: str
    detections: List[DetectionResult]
    has_fire: bool = Field(description="Whether fire was detected")
    has_smoke: bool = Field(description="Whether smoke was detected")
    is_safe: bool = Field(description="No fire or smoke detected")
    total_detections: int


class BatchDetectionResponse(BaseModel):
    """Response for batch folder detection"""
    folder_path: str
    total_images: int
    processed_images: int
    results: List[ImageDetectionResponse]
    summary: Dict[str, Any] = Field(description="Summary statistics")


class CameraInfo(BaseModel):
    """Camera information"""
    camera_id: int
    name: str
    available: bool
    width: Optional[int] = None
    height: Optional[int] = None
    fps: Optional[float] = None


class VideoDetectionResponse(BaseModel):
    """Response for video detection"""
    video_name: str
    video_path: str
    output_video_path: Optional[str] = None
    total_frames: int
    processed_frames: int
    frames_with_fire: int
    frames_with_smoke: int
    frames_safe: int
    fire_percentage: float
    smoke_percentage: float
    has_fire: bool
    has_smoke: bool
    processing_time: float
    fire_timestamps: List[float] = Field(description="Timestamps where fire detected (seconds)")
    smoke_timestamps: List[float] = Field(description="Timestamps where smoke detected (seconds)")


class FrameDetectionResponse(BaseModel):
    """Frame detection response for camera stream"""
    timestamp: float
    frame_number: int
    detections: List[DetectionResult]
    has_fire: bool
    has_smoke: bool
    is_safe: bool
    fps: Optional[float] = None


@app.on_event("startup")
async def load_model():
    """Load YOLO model on startup"""
    global model
    model_path = Path(MODEL_PATH)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    model = YOLO(str(model_path))
    model = YOLO(str(model_path))
    print(f"✅ Model loaded: {MODEL_PATH}")
    print("🛣️  Registered Routes:")
    for route in app.routes:
        print(f"  - {route.path} ({getattr(route, 'name', 'unknown')})")


@app.get("/")
async def root():
    """API root endpoint"""
    return {
        "message": "Fire Detection API",
        "model": MODEL_PATH,
        "endpoints": {
            "list_cameras": "/cameras/list",
            "detect_image": "/detect/image?path=<image_path>",
            "detect_folder": "/detect/folder?path=<folder_path>",
            "detect_video": "/detect/video?path=<video_path>",
            "upload_video": "/detect/upload-video (POST with file)",
            "health": "/health"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_path": MODEL_PATH
    }


def process_single_image(image_path: str, conf_threshold: float = CONFIDENCE_THRESHOLD) -> ImageDetectionResponse:
    """Process a single image and return detection results"""
    if not Path(image_path).exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    # Run inference
    results = model.predict(
        source=image_path,
        conf=conf_threshold,
        verbose=False
    )[0]
    
    detections = []
    has_fire = False
    has_smoke = False
    
    # Parse detections
    if results.boxes is not None and len(results.boxes) > 0:
        for box in results.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            bbox = box.xyxy[0].tolist()
            
            class_name = CLASS_NAMES.get(class_id, "unknown")
            
            detections.append(DetectionResult(
                class_id=class_id,
                class_name=class_name,
                confidence=confidence,
                bbox=bbox
            ))
            
            if class_id == 0:  # fire
                has_fire = True
            elif class_id == 1:  # smoke
                has_smoke = True
    
    is_safe = not (has_fire or has_smoke)
    
    return ImageDetectionResponse(
        image_path=image_path,
        detections=detections,
        has_fire=has_fire,
        has_smoke=has_smoke,
        is_safe=is_safe,
        total_detections=len(detections)
    )


@app.get("/detect/image", response_model=ImageDetectionResponse)
async def detect_image(
    path: str = Query(..., description="Absolute or relative path to image file"),
    confidence: float = Query(CONFIDENCE_THRESHOLD, ge=0.0, le=1.0, description="Confidence threshold")
):
    """
    Detect fire/smoke in a single image
    
    Example: /detect/image?path=C:/path/to/image.jpg&confidence=0.5
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        result = process_single_image(path, confidence)
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")


@app.get("/detect/folder", response_model=BatchDetectionResponse)
async def detect_folder(
    path: str = Query(..., description="Absolute or relative path to folder"),
    confidence: float = Query(CONFIDENCE_THRESHOLD, ge=0.0, le=1.0, description="Confidence threshold"),
    extensions: str = Query("jpg,jpeg,png,bmp", description="Comma-separated image extensions")
):
    """
    Detect fire/smoke in all images in a folder
    
    Example: /detect/folder?path=C:/path/to/folder&confidence=0.5&extensions=jpg,png
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    folder = Path(path)
    if not folder.exists() or not folder.is_dir():
        raise HTTPException(status_code=404, detail=f"Folder not found: {path}")
    
    # Get all images
    ext_list = [f".{e.strip().lower()}" for e in extensions.split(",")]
    image_files = [f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in ext_list]
    
    if not image_files:
        raise HTTPException(status_code=404, detail=f"No images found in folder with extensions: {extensions}")
    
    # Process all images
    results = []
    fire_count = 0
    smoke_count = 0
    safe_count = 0
    total_detections = 0
    
    try:
        for img_file in image_files:
            result = process_single_image(str(img_file), confidence)
            results.append(result)
            
            if result.has_fire:
                fire_count += 1
            if result.has_smoke:
                smoke_count += 1
            if result.is_safe:
                safe_count += 1
            total_detections += result.total_detections
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch detection failed: {str(e)}")
    
    summary = {
        "images_with_fire": fire_count,
        "images_with_smoke": smoke_count,
        "safe_images": safe_count,
        "total_detections": total_detections,
        "average_detections_per_image": round(total_detections / len(results), 2) if results else 0
    }
    
    return BatchDetectionResponse(
        folder_path=path,
        total_images=len(image_files),
        processed_images=len(results),
        results=results,
        summary=summary
    )


def process_frame(frame: np.ndarray, conf_threshold: float) -> tuple:
    """Process frame and return detections + annotated frame"""
    results = model.predict(source=frame, conf=conf_threshold, verbose=False)[0]
    
    # Debug logging
    if results.boxes is not None and len(results.boxes) > 0:
        print(f"🔥 Detected: {len(results.boxes)} objects (Conf: {conf_threshold})")
    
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
            elif class_id == 2:
                # Normal class handling
                color = (255, 0, 0)  # Blue for Normal
            else:
                color = (0, 255, 0)  # Green for unknown
            
            # Draw box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated_frame, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
            cv2.putText(annotated_frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    is_safe = not (has_fire or has_smoke)
    
    return annotated_frame, detections, has_fire, has_smoke, is_safe


def is_url(path: str) -> bool:
    """Check if path is a URL"""
    return path.startswith(('http://', 'https://', 'rtsp://', 'rtmp://'))


def download_youtube_video(youtube_url: str) -> str:
    """Download YouTube video to temp file and return path"""
    try:
        import yt_dlp
        
        # Create temp directory for downloads
        temp_dir = Path(tempfile.gettempdir()) / "fire_detection_videos"
        temp_dir.mkdir(exist_ok=True)
        
        # Generate temp filename
        temp_file = temp_dir / f"youtube_{int(time.time())}.mp4"
        
        ydl_opts = {
            'format': 'best',  # 'best' ensures single file with audio+video, avoiding ffmpeg merge
            'outtmpl': str(temp_file),
            'quiet': False,    # Enable logging for debugging
            'no_warnings': False,
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([youtube_url])
        
        return str(temp_file)
    except ImportError:
        raise HTTPException(
            status_code=500,
            detail="yt-dlp not installed. Install: pip install yt-dlp"
        )
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot download YouTube video: {str(e)}"
        )


@app.get("/detect/video", response_model=VideoDetectionResponse)
async def detect_video(
    path: str = Query(..., description="Video file path, URL, RTSP stream, or YouTube URL"),
    confidence: float = Query(CONFIDENCE_THRESHOLD, ge=0.0, le=1.0, description="Confidence threshold"),
    save_output: bool = Query(True, description="Save annotated video")
):
    """
    Detect fire/smoke in a video file or stream
    
    Supports:
    - Local file: C:/path/to/video.mp4
    - HTTP/HTTPS: http://example.com/video.mp4
    - RTSP stream: rtsp://192.168.1.100:554/stream
    - YouTube: https://www.youtube.com/watch?v=VIDEO_ID
    
    Example: /detect/video?path=C:/path/to/video.mp4&confidence=0.5&save_output=true
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Check if it's a URL or local file
    temp_youtube_file = None
    if is_url(path):
        # Special handling for YouTube URLs
        if 'youtube.com' in path or 'youtu.be' in path:
            video_source = download_youtube_video(path)
            video_name = 'youtube_video'
            temp_youtube_file = video_source  # Track for cleanup
        else:
            # For other URLs (HTTP, RTSP, etc.), use directly with OpenCV
            video_source = path
            video_name = path.split('/')[-1].split('?')[0] or 'stream'
    else:
        # Check if it's a camera index (digit)
        if path.isdigit():
            video_source = int(path)
            video_name = f"camera_{path}"
        else:
            # Local file path
            video_path = Path(path)
            if not video_path.exists():
                raise HTTPException(status_code=404, detail=f"Video not found: {path}")
            video_source = str(video_path)
            video_name = video_path.name
    
    try:
        import cv2
        
        # Open video
        cap = cv2.VideoCapture(video_source)
        if not cap.isOpened():
            raise HTTPException(status_code=500, detail=f"Cannot open video: {path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Prepare output
        output_video_path = None
        video_writer = None
        
        if save_output:
            output_dir = Path("output_videos")
            output_dir.mkdir(exist_ok=True)
            # Generate output filename from video_name
            output_name = Path(video_name).stem + "_detected.mp4"
            output_video_path = output_dir / output_name
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
        
        # Process video
        start_time = time.time()
        frame_idx = 0
        frames_with_fire = 0
        frames_with_smoke = 0
        frames_safe = 0
        fire_timestamps = []
        smoke_timestamps = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_idx += 1
            timestamp = frame_idx / fps if fps > 0 else 0
            
            # Run detection
            results = model.predict(source=frame, conf=confidence, verbose=False)[0]
            
            has_fire = False
            has_smoke = False
            
            # Parse and draw detections
            if results.boxes is not None and len(results.boxes) > 0:
                for box in results.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    conf = float(box.conf[0])
                    class_id = int(box.cls[0])
                    
                    class_name = CLASS_NAMES.get(class_id, "unknown")
                    
                    if class_id == 0:
                        has_fire = True
                        color = (0, 0, 255)
                    elif class_id == 1:
                        has_smoke = True
                        color = (128, 128, 128)
                    else:
                        color = (0, 255, 0)
                    
                    # Draw detection
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    label = f"{class_name}: {conf:.2f}"
                    cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Update stats
            if has_fire:
                frames_with_fire += 1
                fire_timestamps.append(round(timestamp, 2))
            if has_smoke:
                frames_with_smoke += 1
                smoke_timestamps.append(round(timestamp, 2))
            if not has_fire and not has_smoke:
                frames_safe += 1
            
            # Draw info
            status = "DANGER" if (has_fire or has_smoke) else "SAFE"
            color = (0, 0, 255) if (has_fire or has_smoke) else (0, 255, 0)
            cv2.putText(frame, f"Frame: {frame_idx} | {status}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            
            if video_writer:
                video_writer.write(frame)
        
        cap.release()
        if video_writer:
            video_writer.release()
        
        processing_time = time.time() - start_time
        
        response = VideoDetectionResponse(
            video_name=video_name,
            video_path=path,
            output_video_path=str(output_video_path) if output_video_path else None,
            total_frames=frame_count,
            processed_frames=frame_idx,
            frames_with_fire=frames_with_fire,
            frames_with_smoke=frames_with_smoke,
            frames_safe=frames_safe,
            fire_percentage=round(frames_with_fire / frame_idx * 100, 2) if frame_idx > 0 else 0,
            smoke_percentage=round(frames_with_smoke / frame_idx * 100, 2) if frame_idx > 0 else 0,
            has_fire=frames_with_fire > 0,
            has_smoke=frames_with_smoke > 0,
            processing_time=processing_time,
            fire_timestamps=fire_timestamps[:100],  # Limit to first 100
            smoke_timestamps=smoke_timestamps[:100]
        )
        
        # Cleanup temporary YouTube file
        if temp_youtube_file and Path(temp_youtube_file).exists():
            try:
                Path(temp_youtube_file).unlink()
            except:
                pass
        
        return response
    
    except Exception as e:
        # Cleanup on error
        if temp_youtube_file and Path(temp_youtube_file).exists():
            try:
                Path(temp_youtube_file).unlink()
            except:
                pass
        raise HTTPException(status_code=500, detail=f"Video detection failed: {str(e)}")


@app.post("/detect/upload-video", response_model=VideoDetectionResponse)
async def upload_and_detect_video(
    file: UploadFile = File(...),
    confidence: float = Query(CONFIDENCE_THRESHOLD, ge=0.0, le=1.0),
    save_output: bool = Query(True),
    background_tasks: BackgroundTasks = None
):
    """
    Upload and detect fire/smoke in video file
    
    POST with multipart/form-data, field name: file
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Save uploaded file
    temp_dir = Path(tempfile.gettempdir()) / "fire_detection_uploads"
    temp_dir.mkdir(exist_ok=True)
    
    temp_video_path = temp_dir / f"{int(time.time())}_{file.filename}"
    
    try:
        with open(temp_video_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        # Process video using the existing endpoint logic
        result = await detect_video(str(temp_video_path), confidence, save_output)
        
        # Schedule cleanup
        if background_tasks:
            background_tasks.add_task(lambda: temp_video_path.unlink(missing_ok=True))
        
        return result
    
    except Exception as e:
        if temp_video_path.exists():
            temp_video_path.unlink()
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@app.get("/download/video")
async def download_video(path: str = Query(..., description="Path to output video")):
    """Download processed video"""
    video_path = Path(path)
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Video not found")
    
    return FileResponse(
        path=str(video_path),
        media_type="video/mp4",
        filename=video_path.name
    )


@app.get("/cameras/list", response_model=List[CameraInfo])
async def list_cameras(max_test: int = Query(2, ge=1, le=5)):
    """List available cameras (indices 0-1)"""
    cameras = []
    
    # Use ThreadPoolExecutor to prevent blocking the event loop
    loop = asyncio.get_event_loop()
    
    def check_camera(index):
        # CAP_DSHOW is faster on Windows, try it first
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            # Fallback
            cap = cv2.VideoCapture(index)

        available = False
        width, height, fps = None, None, None
        
        if cap.isOpened():
            available = True
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
        
        cap.release()
        return index, available, width, height, fps

    # Check cameras in parallel
    tasks = [loop.run_in_executor(None, check_camera, i) for i in range(max_test)]
    results = await asyncio.gather(*tasks)
    
    for index, available, width, height, fps in results:
        if available:
            cameras.append(CameraInfo(
                camera_id=index,
                name=f"Camera {index}",
                available=available,
                width=width,
                height=height,
                fps=fps
            ))
    
    return cameras


@app.websocket("/ws/video")
async def websocket_video_stream(websocket: WebSocket):
    """
    WebSocket endpoint for real-time video detection streaming
    Send video path via WebSocket to start streaming with live detection
    """
    await websocket.accept()
    
    cap = None
    temp_youtube_file = None
    
    try:
        # Receive video path from client
        data = await websocket.receive_json()
        video_path = data.get("path")
        confidence = data.get("confidence", CONFIDENCE_THRESHOLD)
        
        if not video_path:
            await websocket.send_json({"error": "No video path provided"})
            return
        
        # Handle URL or local file
        if is_url(video_path):
            if 'youtube.com' in video_path or 'youtu.be' in video_path:
                await websocket.send_json({"status": "downloading", "message": "Downloading YouTube video..."})
                video_source = download_youtube_video(video_path)
                temp_youtube_file = video_source
            else:
                video_source = video_path
        elif video_path.isdigit():
            video_source = int(video_path)
        else:
            video_source = video_path
            if not Path(video_source).exists():
                await websocket.send_json({"error": f"Video not found: {video_path}"})
                return
        
        # Open video
        cap = cv2.VideoCapture(video_source)
        if not cap.isOpened():
            await websocket.send_json({"error": f"Cannot open video: {video_path}"})
            return
        
        # Get video info
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        await websocket.send_json({
            "status": "started",
            "fps": fps,
            "total_frames": frame_count
        })
        
        frame_idx = 0
        frames_with_fire = 0
        frames_with_smoke = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_idx += 1
            has_fire = False
            has_smoke = False
            
            # Run detection
            results = model.predict(frame, conf=confidence, verbose=False)[0]
            
            # Draw detections
            if results.boxes is not None and len(results.boxes) > 0:
                for box in results.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    conf = float(box.conf[0])
                    class_id = int(box.cls[0])
                    class_name = CLASS_NAMES.get(class_id, "unknown")
                    
                    if class_id == 0:
                        has_fire = True
                        color = (0, 0, 255)
                    elif class_id == 1:
                        has_smoke = True
                        color = (128, 128, 128)
                    else:
                        color = (0, 255, 0)
                    
                    # Draw box and label
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    label = f"{class_name}: {conf:.2f}"
                    cv2.putText(frame, label, (x1, y1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Update counters
            if has_fire:
                frames_with_fire += 1
            if has_smoke:
                frames_with_smoke += 1
            
            # Draw frame info
            status = "DANGER" if (has_fire or has_smoke) else "SAFE"
            color = (0, 0, 255) if (has_fire or has_smoke) else (0, 255, 0)
            cv2.putText(frame, f"Frame: {frame_idx}/{frame_count} | {status}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            
            # Encode frame to JPEG
            _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            frame_base64 = base64.b64encode(buffer).decode('utf-8')
            
            # Send frame data
            await websocket.send_json({
                "frame": frame_base64,
                "frame_index": frame_idx,
                "total_frames": frame_count,
                "has_fire": has_fire,
                "has_smoke": has_smoke,
                "fire_count": frames_with_fire,
                "smoke_count": frames_with_smoke
            })
            
            # Control frame rate
            await asyncio.sleep(1 / fps if fps > 0 else 0.033)
        
        # Send completion message
        await websocket.send_json({
            "status": "completed",
            "total_frames": frame_idx,
            "frames_with_fire": frames_with_fire,
            "frames_with_smoke": frames_with_smoke
        })
        
    except WebSocketDisconnect:
        print("Client disconnected from video stream")
    except Exception as e:
        try:
            await websocket.send_json({"error": str(e)})
        except:
            pass

    finally:
        if cap:
            cap.release()
        if temp_youtube_file and Path(temp_youtube_file).exists():
            try:
                Path(temp_youtube_file).unlink()
            except:
                pass





@app.websocket("/camera-ws/{camera_id}")
async def websocket_camera_endpoint(
    websocket: WebSocket,
    camera_id: str,
    confidence: float = Query(CONFIDENCE_THRESHOLD, ge=0.0, le=1.0)
):
    """
    WebSocket endpoint for real-time camera detection
    Handles /ws/{camera_id} where camera_id can be a digit (index) or URL
    """
    await websocket.accept()
    
    # Determine video source
    if camera_id.isdigit():
        video_source = int(camera_id)
        # Try DSHOW first
        cap = cv2.VideoCapture(video_source, cv2.CAP_DSHOW)
        if not cap.isOpened():
             print(f"⚠️ CAP_DSHOW failed for camera {video_source}, trying default backend...")
             cap = cv2.VideoCapture(video_source)
    elif is_url(camera_id):
        video_source = camera_id
        cap = cv2.VideoCapture(video_source)
    else:
        # Fallback for other paths, possibly 'video' caught here if defined after?
        # But since we defined /ws/video before, this catches everything else.
        if camera_id == "video":
             # Should not happen because of routing order, but just in case
             await websocket.close()
             return
        video_source = camera_id
        cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        await websocket.send_json({"error": f"Camera/Source {camera_id} not available"})
        await websocket.close()
        return
    
    frame_count = 0
    fps_start = time.time()
    fps = 0.0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                # If it's a file/stream that ended, maybe loop or stop?
                # For cameras, this means disconnect
                break
            
            # Process frame
            annotated_frame, detections, has_fire, has_smoke, is_safe = process_frame(frame, confidence)
            
            # Calculate FPS
            frame_count += 1
            if frame_count % 30 == 0:
                elapsed = time.time() - fps_start
                if elapsed > 0:
                    fps = 30 / elapsed
                fps_start = time.time()
            
            # Encode frame as base64
            _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            frame_base64 = base64.b64encode(buffer).decode('utf-8')
            
            # Send data in the format expected by CameraDetection component
            # It expects { frame: "...", detection: { ... } }
            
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
            
            # Control frame rate slightly to avoid overwhelming
            await asyncio.sleep(0.01)
    
    except WebSocketDisconnect:
        print(f"WebSocket disconnected for camera/source {camera_id}")
    except Exception as e:
        print(f"Error in camera stream: {e}")
        try:
           await websocket.send_json({"error": str(e)})
        except:
           pass
    finally:
        cap.release()


if __name__ == "__main__":
    # Update MODEL_PATH if needed before running
    print(f"🔥 Starting Fire Detection API...")
    print(f"📦 Model: {MODEL_PATH}")
    print(f"🌐 API will be available at: http://localhost:8000")
    print(f"📖 Docs: http://localhost:8000/docs")
    
    uvicorn.run(
        "api_fire_detection:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )
