# 专项微调和复核

从仓库根目录调用脚本。默认把本地素材和输出放在 `experiments/local/`，该目录被 Git 忽略。环境变量可以指向已有文件夹。

| 环境变量 | 目录内容 | 默认位置 |
|---|---|---|
| ROCKFALL_WORK | 工作目录，包含专项实验和各批次输出 | experiments/local |
| ROCKFALL_CLIPS | 各次试验的原始左路 MP4 | 工作目录下的 rock |
| ROCKFALL_REFERENCE | test4.0 素材，包括 bvn 数据与篮球视频 | 工作目录下的 test4.0 |
| ROCKFALL_DATA_ROOT | 历史样本，含 datasets/bvn_aug | 工作目录下的 yolo-rock |
| ROCKFALL_REVIEW_OUT | 对照页和汇总表输出目录 | 工作目录下的复核结果 |

## 训练

在独立工作目录准备相同素材、原始权重、CUDA 和依赖。训练框保存在 [训练补充框.txt](训练补充框.txt)，每段先给视频编号，其余每行从帧号开始，后跟零组或多组中心和宽高，单位为像素。帧号从 0 开始。更换视频后需要重新核对这些人工框。

```powershell
python experiments/build_dataset.py
python experiments/train_blur.py
```

第一步创建专项数据和来源清单。第二步在独立目录生成模糊副本，进行 12 轮微调。首次使用空目录时，结果在 `专项实验/focus/weights/last.pt`。重复实验请换工作目录，避免已有数据目录冲突。原始对照实验可用 `python experiments/train_site.py` 跑 10 轮。两者均从 weights/best.pt 开始，不互相依赖。新权重需复核后再替换本地副本。

## 复查历史实验

- `cache_best.py site` 和 `cache_last.py focus` 分别读取对应训练目录中的 best.pt 与 last.pt。需要原视频、test4_data.json 和图像素材。生成预测缓存后再次执行会跳过已有记录。
- `python experiments/review.py` 用于核对已经保存的原版7段、原版加测、最终复测、兼容复测、test4_data.json 和 focuspred/test4_data.json。它核对输入、输出和配套权重的哈希，并对本次试验约定的片段生成对照页及 CSV。使用不同视频时请修改抽查坐标、文件名及标注说明。
- 当前推理使用的三个模型已放入 [weights](../weights/README.md)。训练集、原始视频、历史检查点和预测缓存单独存储。只进行检测或单元测试无需历史实验文件。
