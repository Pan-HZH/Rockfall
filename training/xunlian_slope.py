"""保留原项目的 YOLO 微调参数。每次训练新建运行目录，不覆盖随包权重。"""
import argparse
import os
import sysconfig
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="落石数据集 YAML 文件")
    p.add_argument("--weights", type=Path, default=ROOT / "weights" / "best.pt")
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "train")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", help="例如 0 或 cpu")
    p.add_argument("--workers", type=int, default=0, help="数据加载进程数，Windows 默认 0")
    p.add_argument("--seed", type=int, default=0, help="训练随机种子")
    p.add_argument("--extra-val", action="store_true", help="标准验证后，额外用 batch=1 再评估一次")
    p.add_argument("--no-amp", action="store_true", help="关闭训练自动混合精度及其前置检查")
    args = p.parse_args()
    for path in (args.data, args.weights):
        if not path.is_file():
            p.error(f"找不到文件：{path}")
    if args.epochs < 1 or args.batch < 1:
        p.error("训练轮数和批量应为正整数")
    if args.workers < 0 or args.seed < 0:
        p.error("数据加载进程数和随机种子不能为负数")
    # 某些 Windows 启动器未传递架构变量，Polars 会在保存首轮权重时才报错。
    # 从当前解释器恢复缺失值，保留 Polars 自身的 CPU 检查。
    if sysconfig.get_platform() == "win-amd64":
        os.environ.setdefault("PROCESSOR_ARCHITECTURE", "AMD64")
    try:
        import polars  # noqa: F401
    except (ImportError, RuntimeError) as exc:
        p.error(f"训练依赖 Polars 不可用，请核对环境。{exc}")
    import torch
    from ultralytics import YOLO

    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    model = YOLO(str(args.weights.resolve()))
    model.train(
        data=str(args.data.resolve()), imgsz=640, epochs=args.epochs, batch=args.batch,
        workers=args.workers, seed=args.seed, device=device, amp=not args.no_amp,
        patience=40, cos_lr=True, warmup_epochs=3,
        hsv_h=0.02, hsv_s=0.40, hsv_v=0.50, degrees=90.0, translate=0.25,
        scale=0.50, fliplr=0.5, flipud=0.0, mosaic=0.70, mixup=0.0, close_mosaic=20,
        project=str(args.out.resolve()), name="rockfall_slope", exist_ok=False, plots=True,
    )
    best = model.trainer.best
    if not best.is_file():
        raise RuntimeError(f"训练结束但未找到最佳权重，请检查训练日志及验证集。权重路径 {best}")
    print(f"最佳权重：{best}")
    # 当前版本的 Ultralytics 在训练结束后已经自动验证 best.pt。
    if args.extra_val:
        YOLO(str(best)).val(data=str(args.data.resolve()), imgsz=640, batch=1,
                            device=device, workers=args.workers, plots=True,
                            project=str(args.out.resolve()), name="val", exist_ok=False)


if __name__ == "__main__":
    main()
