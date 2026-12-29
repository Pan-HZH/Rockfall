# 模型文件

把下列三个文件放在本目录，运行 `python tools/check_weights.py` 与 [SHA256SUMS](SHA256SUMS) 核对。仓库只跟踪版本清单，模型文件在本地和配套的权重压缩包中单独保存。

| 文件 | 用途 | 版本来源 |
|---|---|---|
| best.pt | 主模型 | 原始 rockfall_slope_640_b4 |
| slope_small.pt | 远处小石块补检 | 模糊素材微调第 12 轮 last.pt |
| yolov8s.pt | 人员过滤 | 本地 COCO 检测模型 |

要使用自训练模型，传入 `--weights`。自定义模型的哈希会和配套清单不同。请在验证新版本后一起更新文档、清单和评测记录。
