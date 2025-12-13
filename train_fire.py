import argparse
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError as exc:
    raise SystemExit(
        "ultralytics is required. Install with: pip install ultralytics"
    ) from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLOv8 model on fire dataset with LoRA")
    parser.add_argument("--data", type=Path, default=Path("fire.yaml"), help="Path to dataset YAML")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Base model weights")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--name", type=str, default="fire-yolov8n", help="Run name for outputs")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience")
    parser.add_argument("--optimizer", type=str, default="AdamW", help="Optimizer (SGD/Adam/AdamW)")
    parser.add_argument("--lr0", type=float, default=0.001, help="Initial learning rate")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final learning rate factor")
    parser.add_argument("--weight-decay", type=float, default=0.0005, help="Weight decay")
    parser.add_argument("--warmup-epochs", type=int, default=3, help="Warmup epochs")
    parser.add_argument("--cos-lr", action="store_true", default=True, help="Cosine LR scheduler")
    parser.add_argument("--augment", action="store_true", default=True, help="Enable augmentation")
    parser.add_argument("--hsv-h", type=float, default=0.015, help="HSV hue augmentation")
    parser.add_argument("--hsv-s", type=float, default=0.7, help="HSV saturation augmentation")
    parser.add_argument("--hsv-v", type=float, default=0.4, help="HSV value augmentation")
    parser.add_argument("--degrees", type=float, default=0.0, help="Rotation degrees")
    parser.add_argument("--translate", type=float, default=0.1, help="Translation fraction")
    parser.add_argument("--scale", type=float, default=0.5, help="Scale factor")
    parser.add_argument("--shear", type=float, default=0.0, help="Shear degrees")
    parser.add_argument("--perspective", type=float, default=0.0, help="Perspective distortion")
    parser.add_argument("--flipud", type=float, default=0.0, help="Vertical flip probability")
    parser.add_argument("--fliplr", type=float, default=0.5, help="Horizontal flip probability")
    parser.add_argument("--mosaic", type=float, default=1.0, help="Mosaic augmentation probability")
    parser.add_argument("--mixup", type=float, default=0.15, help="Mixup augmentation probability")
    parser.add_argument("--copy-paste", type=float, default=0.3, help="Copy-paste augmentation probability")
    parser.add_argument("--workers", type=int, default=8, help="Data loader workers")
    parser.add_argument("--cache", action="store_true", help="Cache images for faster training")
    parser.add_argument("--device", type=str, default="0", help="Device (cpu or cuda device like 0/1)")
    parser.add_argument("--pretrained", action="store_true", default=True, help="Use pretrained weights")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)
    
    train_kwargs = {
        "data": str(args.data),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "name": args.name,
        "patience": args.patience,
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "lrf": args.lrf,
        "weight_decay": args.weight_decay,
        "warmup_epochs": args.warmup_epochs,
        "cos_lr": args.cos_lr,
        "hsv_h": args.hsv_h,
        "hsv_s": args.hsv_s,
        "hsv_v": args.hsv_v,
        "degrees": args.degrees,
        "translate": args.translate,
        "scale": args.scale,
        "shear": args.shear,
        "perspective": args.perspective,
        "flipud": args.flipud,
        "fliplr": args.fliplr,
        "mosaic": args.mosaic,
        "mixup": args.mixup,
        "copy_paste": args.copy_paste,
        "workers": args.workers,
        "device": args.device,
        "pretrained": args.pretrained,
        "save": True,
        "save_period": 10,
        "val": True,
        "plots": True,
        "verbose": True,
    }
    
    if args.cache:
        train_kwargs["cache"] = True
    
    # Auto-detect CUDA availability
    import torch
    if args.device == "0" and not torch.cuda.is_available():
        print("⚠️  CUDA not available, switching to CPU")
        train_kwargs["device"] = "cpu"
    
    print("=" * 60)
    print("🔥 Fire Detection YOLO Training Configuration")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Dataset: {args.data}")
    print(f"Epochs: {args.epochs}")
    print(f"Image size: {args.imgsz}")
    print(f"Batch size: {args.batch}")
    print(f"Optimizer: {args.optimizer}")
    print(f"Learning rate: {args.lr0} → {args.lr0 * args.lrf}")
    print(f"Early stopping patience: {args.patience}")
    print(f"Augmentations: mosaic={args.mosaic}, mixup={args.mixup}, copy_paste={args.copy_paste}")
    print("=" * 60)
    
    results = model.train(**train_kwargs)
    
    print("\n" + "=" * 60)
    print("✅ Training completed!")
    print(f"Best weights saved to: runs/detect/{args.name}/weights/best.pt")
    print("=" * 60)


if __name__ == "__main__":
    main()
