"""
Real-time Fire Detection from Camera/Video Stream
Supports multiple camera sources (built-in webcam, USB cameras, IP cameras, RTSP streams)
"""
import argparse
import time
from pathlib import Path
from typing import Optional, Dict, Any, List
import threading
import queue

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError as exc:
    raise SystemExit("ultralytics required. Install: pip install ultralytics") from exc


class FireDetectionCamera:
    """Real-time fire detection from camera/video stream"""
    
    def __init__(
        self,
        model_path: str,
        confidence: float = 0.5,
        camera_source: int | str = 0,
        display_width: int = 1280,
        display_height: int = 720,
        fps_limit: int = 30
    ):
        """
        Args:
            model_path: Path to trained YOLO model
            confidence: Detection confidence threshold
            camera_source: Camera source (0 for default webcam, 1 for USB cam, or RTSP URL)
            display_width: Display window width
            display_height: Display window height
            fps_limit: Maximum FPS for processing
        """
        self.model_path = model_path
        self.confidence = confidence
        self.camera_source = camera_source
        self.display_width = display_width
        self.display_height = display_height
        self.fps_limit = fps_limit
        
        self.model: Optional[YOLO] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.running = False
        
        # Statistics
        self.frame_count = 0
        self.fire_detected_count = 0
        self.smoke_detected_count = 0
        self.fps = 0.0
        
        # Alert settings
        self.alert_enabled = True
        self.alert_cooldown = 5  # seconds between alerts
        self.last_alert_time = 0
        
        # Class names and colors
        self.class_names = {0: "FIRE", 1: "SMOKE", 2: "NORMAL"}
        self.class_colors = {
            0: (0, 0, 255),    # Red for fire
            1: (128, 128, 128),  # Gray for smoke
            2: (0, 255, 0)     # Green for normal
        }
    
    def load_model(self) -> None:
        """Load YOLO model"""
        model_path = Path(self.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        print(f"📦 Loading model: {self.model_path}")
        self.model = YOLO(str(model_path))
        print("✅ Model loaded successfully")
    
    def open_camera(self) -> bool:
        """Open camera/video source"""
        print(f"📹 Opening camera source: {self.camera_source}")
        
        # Convert to int if it's a digit string
        if isinstance(self.camera_source, str) and self.camera_source.isdigit():
            self.camera_source = int(self.camera_source)
        
        self.cap = cv2.VideoCapture(self.camera_source)
        
        if not self.cap.isOpened():
            print(f"❌ Failed to open camera: {self.camera_source}")
            return False
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.display_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.display_height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps_limit)
        
        # Get actual properties
        actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        
        print(f"✅ Camera opened: {actual_width}x{actual_height} @ {actual_fps:.1f} FPS")
        return True
    
    def draw_detections(self, frame: np.ndarray, results) -> np.ndarray:
        """Draw detection boxes and labels on frame"""
        has_fire = False
        has_smoke = False
        
        if results.boxes is not None and len(results.boxes) > 0:
            for box in results.boxes:
                # Get box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                
                if class_id == 0:
                    has_fire = True
                    self.fire_detected_count += 1
                elif class_id == 1:
                    has_smoke = True
                    self.smoke_detected_count += 1
                
                # Get class name and color
                class_name = self.class_names.get(class_id, "UNKNOWN")
                color = self.class_colors.get(class_id, (255, 255, 255))
                
                # Draw bounding box
                thickness = 3 if class_id in [0, 1] else 2
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
                
                # Draw label background
                label = f"{class_name}: {confidence:.2f}"
                (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
                
                # Draw label text
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Trigger alert if fire/smoke detected
        if (has_fire or has_smoke) and self.alert_enabled:
            current_time = time.time()
            if current_time - self.last_alert_time > self.alert_cooldown:
                self.trigger_alert(has_fire, has_smoke)
                self.last_alert_time = current_time
        
        return frame
    
    def trigger_alert(self, has_fire: bool, has_smoke: bool) -> None:
        """Trigger alert (can be extended to send notifications)"""
        alert_msg = []
        if has_fire:
            alert_msg.append("🔥 FIRE")
        if has_smoke:
            alert_msg.append("💨 SMOKE")
        
        print(f"\n{'='*50}")
        print(f"⚠️  ALERT: {' + '.join(alert_msg)} DETECTED!")
        print(f"{'='*50}\n")
        
        # TODO: Add notification logic here (email, SMS, webhook, etc.)
    
    def draw_info_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Draw information overlay on frame"""
        h, w = frame.shape[:2]
        overlay_height = 120
        overlay = frame.copy()
        
        # Semi-transparent background
        cv2.rectangle(overlay, (0, 0), (w, overlay_height), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        
        # Title
        cv2.putText(frame, "Fire Detection System", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        
        # Stats
        stats_y = 60
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, stats_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Frames: {self.frame_count}", (150, stats_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        stats_y += 30
        cv2.putText(frame, f"Fire Detected: {self.fire_detected_count}", (10, stats_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(frame, f"Smoke Detected: {self.smoke_detected_count}", (300, stats_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 2)
        
        # Controls help
        help_text = "Q: Quit | SPACE: Toggle Alert | S: Screenshot"
        cv2.putText(frame, help_text, (10, h - 15), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return frame
    
    def run(self) -> None:
        """Main detection loop"""
        if not self.open_camera():
            return
        
        self.load_model()
        self.running = True
        
        print("\n" + "="*60)
        print("🔥 Fire Detection Camera Started")
        print("="*60)
        print("Controls:")
        print("  Q or ESC - Quit")
        print("  SPACE - Toggle alert sound")
        print("  S - Save screenshot")
        print("="*60 + "\n")
        
        # FPS calculation
        fps_start_time = time.time()
        fps_frame_count = 0
        
        window_name = "Fire Detection - Camera"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        
        try:
            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    print("❌ Failed to read frame")
                    break
                
                # Run detection
                results = self.model.predict(
                    source=frame,
                    conf=self.confidence,
                    verbose=False
                )[0]
                
                # Draw detections
                frame = self.draw_detections(frame, results)
                
                # Calculate FPS
                fps_frame_count += 1
                if fps_frame_count >= 30:
                    fps_end_time = time.time()
                    self.fps = fps_frame_count / (fps_end_time - fps_start_time)
                    fps_start_time = fps_end_time
                    fps_frame_count = 0
                
                # Draw overlay
                frame = self.draw_info_overlay(frame)
                
                # Display frame
                cv2.imshow(window_name, frame)
                
                self.frame_count += 1
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # Q or ESC
                    print("🛑 Stopping...")
                    break
                elif key == ord(' '):  # SPACE
                    self.alert_enabled = not self.alert_enabled
                    status = "ENABLED" if self.alert_enabled else "DISABLED"
                    print(f"🔔 Alerts {status}")
                elif key == ord('s'):  # S
                    screenshot_path = f"screenshot_{int(time.time())}.jpg"
                    cv2.imwrite(screenshot_path, frame)
                    print(f"📸 Screenshot saved: {screenshot_path}")
        
        finally:
            self.cleanup()
    
    def cleanup(self) -> None:
        """Release resources"""
        self.running = False
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
        
        print("\n" + "="*60)
        print("📊 Session Statistics")
        print("="*60)
        print(f"Total frames processed: {self.frame_count}")
        print(f"Fire detections: {self.fire_detected_count}")
        print(f"Smoke detections: {self.smoke_detected_count}")
        print(f"Average FPS: {self.fps:.2f}")
        print("="*60)


def list_available_cameras(max_test: int = 5) -> List[int]:
    """List available camera indices"""
    available = []
    print("🔍 Detecting available cameras...")
    
    for i in range(max_test):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available.append(i)
                print(f"  ✅ Camera {i} - Available")
            cap.release()
    
    if not available:
        print("  ❌ No cameras found")
    
    return available


def main():
    parser = argparse.ArgumentParser(description="Real-time Fire Detection from Camera")
    parser.add_argument("--model", type=str, default="runs/detect/fire-yolov8n8/weights/best.pt",
                       help="Path to trained model")
    parser.add_argument("--source", type=str, default="0",
                       help="Camera source: 0 (default webcam), 1 (USB cam), or RTSP URL")
    parser.add_argument("--conf", type=float, default=0.5,
                       help="Confidence threshold")
    parser.add_argument("--width", type=int, default=1280,
                       help="Display width")
    parser.add_argument("--height", type=int, default=720,
                       help="Display height")
    parser.add_argument("--fps", type=int, default=30,
                       help="FPS limit")
    parser.add_argument("--list-cameras", action="store_true",
                       help="List available cameras and exit")
    
    args = parser.parse_args()
    
    # List cameras if requested
    if args.list_cameras:
        available = list_available_cameras()
        if available:
            print(f"\n💡 Use --source <camera_id> to select a camera")
            print(f"   Example: python camera_fire_detection.py --source 1")
        return
    
    # Create and run detector
    detector = FireDetectionCamera(
        model_path=args.model,
        confidence=args.conf,
        camera_source=args.source,
        display_width=args.width,
        display_height=args.height,
        fps_limit=args.fps
    )
    
    detector.run()


if __name__ == "__main__":
    main()
