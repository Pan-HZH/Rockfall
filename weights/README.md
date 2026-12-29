# 模型文件

本目录包含当前默认检测流程需要的三份权重。克隆仓库或下载 ZIP 后，在项目根目录运行 `python tools/check_weights.py`，按 [SHA256SUMS](SHA256SUMS) 校验三个文件。也可以点击下表文件名单独下载。

| 文件 | 用途 | 版本来源 |
|---|---|---|
| [best.pt](https://github.com/Pan-HZH/Rockfall/raw/refs/heads/main/weights/best.pt) | 主模型 | 原始 rockfall_slope_640_b4 |
| [slope_small.pt](https://github.com/Pan-HZH/Rockfall/raw/refs/heads/main/weights/slope_small.pt) | 远处小石块补检 | 模糊素材微调第 12 轮 last.pt |
| [yolov8s.pt](https://github.com/Pan-HZH/Rockfall/raw/refs/heads/main/weights/yolov8s.pt) | 人员过滤 | 本地 COCO 检测模型 |

要使用自训练模型，传入 `--weights`。自定义模型的哈希会和配套清单不同。请在验证新版本后一起更新文档、清单和评测记录。
