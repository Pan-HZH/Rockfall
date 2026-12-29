from pathlib import Path
from os import environ

LEGACY_DIR = Path(environ.get("ROCKFALL_LEGACY", Path(__file__).resolve().parent / "local"))

from ultralytics import YOLO
import torch


# =========================================================
# 右侧斜坡漏检石头补标后重训：bvn_aug（599 训练 / 94 验证）+ 640/b4
# 从 rockfall_far_640_b4/best.pt 微调，补 24 张右侧斜坡浅色小石样本
# 目标: 提右侧斜坡小落石置信度, 避免第10秒这类石头被低置信度过滤漏检
# =========================================================

DATA_YAML = str(LEGACY_DIR / 'yolo_bvn_aug.yaml')

# 从上次训练产物微调（保留已学会特征），而非从 yolov8s.pt 重头训
MODEL_PATH = (str(LEGACY_DIR / 'runs/detect/rockfall_far_640_b4/weights/best.pt'))

PROJECT_DIR = str(LEGACY_DIR / 'runs/detect')
DEVICE = 0 if torch.cuda.is_available() else "cpu"

IMG_SIZE = 640
EPOCHS = 100
WORKERS = 0
BATCH = 4
RUN_NAME = f"rockfall_slope_{IMG_SIZE}_b{BATCH}"


def main():
    print("========== 当前训练设备信息 ==========")
    print(f"torch 版本：{torch.__version__}")
    print(f"CUDA 是否可用：{torch.cuda.is_available()}")
    print(f"当前使用设备：{DEVICE}")
    print(f"训练配置：imgsz={IMG_SIZE} batch={BATCH} epochs={EPOCHS}")
    print(f"数据集：{DATA_YAML}")
    print(f"起始模型：{MODEL_PATH}")
    print("====================================")
    model = YOLO(MODEL_PATH)

    model.train(
        data=DATA_YAML,
        imgsz=IMG_SIZE,
        epochs=EPOCHS,
        batch=BATCH,
        workers=WORKERS,
        device=DEVICE,

        patience=40,
        cos_lr=True,
        warmup_epochs=3,

        # 数据增强（与已验证配置一致）
        hsv_h=0.02,
        hsv_s=0.40,
        hsv_v=0.50,
        degrees=90.0,
        translate=0.25,
        scale=0.50,
        fliplr=0.5,
        flipud=0.0,
        mosaic=0.70,
        mixup=0.00,
        close_mosaic=20,

        project=PROJECT_DIR,
        name=RUN_NAME,
        exist_ok=True,
        plots=True,
    )

    best_model_path = rf"{PROJECT_DIR}\{RUN_NAME}\weights\best.pt"
    best_model = YOLO(best_model_path)

    metrics = best_model.val(
        data=DATA_YAML,
        imgsz=IMG_SIZE,
        batch=1,
        device=DEVICE,
        plots=True
    )

    print("========== 训练与验证完成 ==========")
    print(f"最佳模型路径：{best_model_path}")
    print(metrics)


if __name__ == "__main__":
    main()
