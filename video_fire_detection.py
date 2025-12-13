"""
Video Fire Detection - Process video files and save annotated results
Supports batch video processing with fire/smoke detection
"""
import argparse
import time
from pathlib import Path
from typing import Optional, Dict, List
import json

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError as exc:
    raise SystemExit("ultralytics required. Install: pip install ultralytics opencv-python") from exc


class VideoFireDetector:
    """Process video files for fire/smoke detection"""
    
    def __init__(
        self,
        model_path: str,
        confidence: float = 0.5,
        output_dir: str = "output_videos",
        save_video: bool = True,
        save_report: bool = True
    ):
        self.model_path = model_path
        self.confidence = confidence
        self.output_dir = Path(output_dir)
        self.save_video = save_video
        self.save_report = save_report
        
        # Create output directory
        self.output_dir.mkdir(exist_ok=True)
        
        self.model: Optional[YOLO] = None
        
        # Class info
        self.class_names = {0: "FIRE", 1: "SMOKE", 2: "NORMAL"}
        self.class_colors = {
            0: (0, 0, 255),    # Red
            1: (128, 128, 128),  # Gray
            2: (0, 255, 0)     # Green
        }
    
    def load_model(self) -> None:
        """Load YOLO model"""
        model_path = Path(self.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        print(f"📦 Loading model: {self.model_path}")
        self.model = YOLO(str(model_path))
        print("✅ Model loaded successfully")
    
    def process_video(self, video_path: str) -> Dict:
        """Process a single video file"""
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        
        print(f"\n{'='*60}")
        print(f"🎥 Processing: {video_path.name}")
        print(f"{'='*60}")
        
        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = frame_count / fps if fps > 0 else 0
        
        print(f"📊 Video info: {width}x{height} @ {fps:.1f} FPS")
        print(f"⏱️  Duration: {duration:.1f}s ({frame_count} frames)")
        
        # Prepare output video writer
        output_video_path = None
        video_writer = None
        
        if self.save_video:
            output_video_path = self.output_dir / f"{video_path.stem}_detected{video_path.suffix}"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(
                str(output_video_path),
                fourcc,
                fps,
                (width, height)
            )
        
        # Statistics
        stats = {
            "video_name": video_path.name,
            "video_path": str(video_path),
            "output_path": str(output_video_path) if output_video_path else None,
            "width": width,
            "height": height,
            "fps": fps,
            "total_frames": frame_count,
            "duration_seconds": duration,
            "processed_frames": 0,
            "frames_with_fire": 0,
            "frames_with_smoke": 0,
            "frames_safe": 0,
            "total_fire_detections": 0,
            "total_smoke_detections": 0,
            "fire_timestamps": [],
            "smoke_timestamps": [],
            "processing_time": 0,
            "average_fps": 0
        }
        
        # Process frames
        start_time = time.time()
        frame_idx = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_idx += 1
                timestamp = frame_idx / fps if fps > 0 else 0
                
                # Run detection
                results = self.model.predict(
                    source=frame,
                    conf=self.confidence,
                    verbose=False
                )[0]
                
                # Parse detections
                has_fire = False
                has_smoke = False
                fire_count = 0
                smoke_count = 0
                
                annotated_frame = frame.copy()
                
                if results.boxes is not None and len(results.boxes) > 0:
                    for box in results.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                        confidence = float(box.conf[0])
                        class_id = int(box.cls[0])
                        
                        class_name = self.class_names.get(class_id, "UNKNOWN")
                        color = self.class_colors.get(class_id, (255, 255, 255))
                        
                        if class_id == 0:
                            has_fire = True
                            fire_count += 1
                        elif class_id == 1:
                            has_smoke = True
                            smoke_count += 1
                        
                        # Draw detection
                        thickness = 3 if class_id in [0, 1] else 2
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, thickness)
                        
                        label = f"{class_name}: {confidence:.2f}"
                        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                        cv2.rectangle(annotated_frame, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
                        cv2.putText(annotated_frame, label, (x1, y1 - 5), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Update stats
                stats["processed_frames"] += 1
                stats["total_fire_detections"] += fire_count
                stats["total_smoke_detections"] += smoke_count
                
                if has_fire:
                    stats["frames_with_fire"] += 1
                    stats["fire_timestamps"].append(round(timestamp, 2))
                
                if has_smoke:
                    stats["frames_with_smoke"] += 1
                    stats["smoke_timestamps"].append(round(timestamp, 2))
                
                if not has_fire and not has_smoke:
                    stats["frames_safe"] += 1
                
                # Draw info overlay
                self._draw_frame_info(annotated_frame, frame_idx, timestamp, has_fire, has_smoke)
                
                # Write output video
                if video_writer is not None:
                    video_writer.write(annotated_frame)
                
                # Progress
                if frame_idx % 30 == 0 or frame_idx == frame_count:
                    progress = (frame_idx / frame_count) * 100
                    elapsed = time.time() - start_time
                    current_fps = frame_idx / elapsed if elapsed > 0 else 0
                    eta = (frame_count - frame_idx) / current_fps if current_fps > 0 else 0
                    
                    print(f"Progress: {progress:.1f}% ({frame_idx}/{frame_count}) | "
                          f"FPS: {current_fps:.1f} | ETA: {eta:.1f}s", end='\r')
        
        finally:
            cap.release()
            if video_writer is not None:
                video_writer.release()
        
        # Finalize stats
        stats["processing_time"] = time.time() - start_time
        stats["average_fps"] = stats["processed_frames"] / stats["processing_time"] if stats["processing_time"] > 0 else 0
        
        # Save report
        if self.save_report:
            report_path = self.output_dir / f"{video_path.stem}_report.json"
            with open(report_path, 'w', encoding='utf-8') as f:
                json.dump(stats, f, indent=2, ensure_ascii=False)
            print(f"\n📄 Report saved: {report_path}")
        
        # Print summary
        self._print_summary(stats)
        
        return stats
    
    def _draw_frame_info(self, frame: np.ndarray, frame_idx: int, timestamp: float, 
                         has_fire: bool, has_smoke: bool) -> None:
        """Draw frame information overlay"""
        h, w = frame.shape[:2]
        
        # Status indicator
        if has_fire or has_smoke:
            status = "⚠️ DANGER"
            color = (0, 0, 255)
        else:
            status = "✓ SAFE"
            color = (0, 255, 0)
        
        # Top bar
        cv2.rectangle(frame, (0, 0), (w, 40), (0, 0, 0), -1)
        cv2.putText(frame, f"Frame: {frame_idx} | Time: {timestamp:.2f}s | {status}", 
                   (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Detection flags
        y_pos = h - 20
        if has_fire:
            cv2.putText(frame, "🔥 FIRE", (10, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            y_pos -= 30
        if has_smoke:
            cv2.putText(frame, "💨 SMOKE", (10, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (128, 128, 128), 2)
    
    def _print_summary(self, stats: Dict) -> None:
        """Print processing summary"""
        print(f"\n{'='*60}")
        print("📊 DETECTION SUMMARY")
        print(f"{'='*60}")
        print(f"Video: {stats['video_name']}")
        print(f"Processed: {stats['processed_frames']} frames in {stats['processing_time']:.1f}s")
        print(f"Processing FPS: {stats['average_fps']:.1f}")
        print(f"\n🔍 Detections:")
        print(f"  - Frames with FIRE: {stats['frames_with_fire']} ({stats['frames_with_fire']/stats['processed_frames']*100:.1f}%)")
        print(f"  - Frames with SMOKE: {stats['frames_with_smoke']} ({stats['frames_with_smoke']/stats['processed_frames']*100:.1f}%)")
        print(f"  - Safe frames: {stats['frames_safe']} ({stats['frames_safe']/stats['processed_frames']*100:.1f}%)")
        print(f"\n🔢 Total detections:")
        print(f"  - Fire objects: {stats['total_fire_detections']}")
        print(f"  - Smoke objects: {stats['total_smoke_detections']}")
        
        # Show first few timestamps
        if stats['fire_timestamps']:
            print(f"\n🔥 Fire detected at (first 5): {stats['fire_timestamps'][:5]}s")
        if stats['smoke_timestamps']:
            print(f"💨 Smoke detected at (first 5): {stats['smoke_timestamps'][:5]}s")
        
        if stats['output_path']:
            print(f"\n💾 Output video: {stats['output_path']}")
        print(f"{'='*60}")
    
    def process_batch(self, video_paths: List[str]) -> List[Dict]:
        """Process multiple videos"""
        results = []
        
        print(f"\n{'='*60}")
        print(f"🎬 Processing {len(video_paths)} videos")
        print(f"{'='*60}")
        
        for idx, video_path in enumerate(video_paths, 1):
            print(f"\n[{idx}/{len(video_paths)}]")
            try:
                stats = self.process_video(video_path)
                results.append(stats)
            except Exception as e:
                print(f"❌ Error processing {video_path}: {e}")
                results.append({
                    "video_name": Path(video_path).name,
                    "error": str(e)
                })
        
        # Save batch report
        if self.save_report and len(results) > 1:
            batch_report_path = self.output_dir / f"batch_report_{int(time.time())}.json"
            with open(batch_report_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"\n📄 Batch report saved: {batch_report_path}")
        
        return results


def main():
    parser = argparse.ArgumentParser(description="Video Fire Detection")
    parser.add_argument("--video", type=str, help="Path to single video file")
    parser.add_argument("--videos", type=str, nargs='+', help="Paths to multiple video files")
    parser.add_argument("--folder", type=str, help="Folder containing videos")
    parser.add_argument("--model", type=str, default="runs/detect/fire-yolov8n8/weights/best.pt",
                       help="Path to trained model")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--output-dir", type=str, default="output_videos", help="Output directory")
    parser.add_argument("--no-video", action="store_true", help="Skip saving output video (faster)")
    parser.add_argument("--no-report", action="store_true", help="Skip saving report")
    parser.add_argument("--extensions", type=str, default="mp4,avi,mov,mkv", 
                       help="Video extensions for folder mode")
    
    args = parser.parse_args()
    
    # Collect video paths
    video_paths = []
    
    if args.video:
        video_paths.append(args.video)
    
    if args.videos:
        video_paths.extend(args.videos)
    
    if args.folder:
        folder = Path(args.folder)
        if not folder.exists():
            print(f"❌ Folder not found: {args.folder}")
            return
        
        ext_list = [f".{e.strip().lower()}" for e in args.extensions.split(",")]
        found_videos = [str(f) for f in folder.iterdir() 
                       if f.is_file() and f.suffix.lower() in ext_list]
        video_paths.extend(found_videos)
        print(f"📁 Found {len(found_videos)} videos in folder")
    
    if not video_paths:
        print("❌ No videos specified. Use --video, --videos, or --folder")
        print("\nExamples:")
        print("  Single video:  python video_fire_detection.py --video test.mp4")
        print("  Multiple:      python video_fire_detection.py --videos video1.mp4 video2.mp4")
        print("  Folder:        python video_fire_detection.py --folder ./videos")
        return
    
    # Create detector
    detector = VideoFireDetector(
        model_path=args.model,
        confidence=args.conf,
        output_dir=args.output_dir,
        save_video=not args.no_video,
        save_report=not args.no_report
    )
    
    detector.load_model()
    
    # Process videos
    if len(video_paths) == 1:
        detector.process_video(video_paths[0])
    else:
        detector.process_batch(video_paths)
    
    print("\n✅ All videos processed!")


if __name__ == "__main__":
    main()
