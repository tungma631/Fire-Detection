import cv2
from ultralytics import YOLO
import sys
import os

# Configuration
MODEL_PATH = "runs/detect/fire-custom3/weights/best.pt"

def test_model(source_path):
    print(f"📦 Loading model from: {MODEL_PATH}")
    if not os.path.exists(MODEL_PATH):
        print("❌ Model file not found!")
        return

    try:
        model = YOLO(MODEL_PATH)
        print(f"✅ Model loaded successfully.")
        print(f"📋 Model Classes: {model.names}")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return

    print(f"🎥 Testing on source: {source_path}")
    
    # Check if source is an image or video/webcam
    if str(source_path).isdigit() or str(source_path).endswith(('.mp4', '.avi', '.mov', '.mkv')):
        # Video mode
        cap = cv2.VideoCapture(int(source_path) if str(source_path).isdigit() else source_path)
        
        cv2.namedWindow("YOLOv8 Inference", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("YOLOv8 Inference", 1280, 720) # Resize window to fit screen

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            # Run inference with LOWER confidence
            results = model.predict(frame, conf=0.15, verbose=False)[0]
            annotated_frame = results.plot()
            
            # Print detections in console
            if len(results.boxes) > 0:
                print(f"🔥 Detected: {len(results.boxes)} objects")
                for box in results.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    name = model.names[cls_id]
                    print(f"   -> {name} ({conf:.2f})")

            cv2.imshow("YOLOv8 Inference", annotated_frame)
            
            # Exit on 'q' OR if window is closed (X button)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            if cv2.getWindowProperty("YOLOv8 Inference", cv2.WND_PROP_VISIBLE) < 1:
                break
                
        cap.release()
        
    else:
        # Image mode
        if not os.path.exists(source_path):
             print(f"❌ Image file not found: {source_path}")
             return
             
        results = model.predict(source_path, conf=0.25)[0]
        results.show() # Built-in ultralytics show method
        print(f"📊 Detected {len(results.boxes)} objects.")

    cv2.destroyAllWindows()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        source = sys.argv[1]
    else:
        print("⚠️ No input provided. Using webcam (0) as default.")
        print("Usage: python test_model_standalone.py <path_to_image_or_video>")
        source = "0"
    
    test_model(source)
