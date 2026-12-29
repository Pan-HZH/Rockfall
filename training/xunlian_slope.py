"""保留原项目的 YOLO 微调参数。每次训练新建运行目录，不覆盖随包权重。"""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="落石数据集 YAML 文件")
    p.add_argument("--weights", type=Path, default=ROOT / "weights" / "best.pt")
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "train")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", help="例如 0 或 cpu")
    args = p.parse_args()
    for path in (args.data, args.weights):
        if not path.is_file():
            p.error(f"找不到文件：{path}")
    if args.epochs < 1 or args.batch < 1:
        p.error("训练轮数和批量应为正整数")
    import torch
    from ultralytics import YOLO

    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    model = YOLO(str(args.weights.resolve()))
    model.train(
        data=str(args.data.resolve()), imgsz=640, epochs=args.epochs, batch=args.batch,
        workers=0, device=device, patience=40, cos_lr=True, warmup_epochs=3,
        hsv_h=0.02, hsv_s=0.40, hsv_v=0.50, degrees=90.0, translate=0.25,
        scale=0.50, fliplr=0.5, flipud=0.0, mosaic=0.70, mixup=0.0, close_mosaic=20,
        project=str(args.out.resolve()), name="rockfall_slope", exist_ok=False, plots=True,
    )
    best = model.trainer.best
    print(f"最佳权重：{best}")
    YOLO(str(best)).val(data=str(args.data.resolve()), imgsz=640, batch=1,
                        device=device, plots=True, project=str(args.out.resolve()), name="val")


if __name__ == "__main__":
    main()
