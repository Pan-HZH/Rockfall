# 落石检测与跟踪

用单路视频检测落石，输出二维轨迹、像素速度和带编号的视频。默认启用小目标补检、人员过滤和遮挡后的编号接续。

> **仓库说明**　受仓库所有者 Pan-HZH 委托，OpenAI Codex 整理并上传了本仓库的代码、模型权重及配套文件，编写了项目介绍和使用说明，并基于 Pan-HZH 提供的原始代码与试验素材，协助优化和验证落石检测与跟踪功能。

[使用说明](docs/usage.md) · [模型清单](weights/README.md) · [训练与复核](experiments/README.md) · [历史双目代码](legacy/README.md) · [版本记录](CHANGELOG.md)

## 快速开始

使用 Python 3.11 和独立环境。需要显卡加速时，先安装与设备匹配的 PyTorch。克隆仓库或下载源码 ZIP 即可获得 [三份配套权重](weights/README.md)，合计约 67.6 MB。解压或克隆后，在仓库根目录执行以下命令。

```powershell
python -m pip install -r requirements.txt
python tools/check_weights.py
python mono_track.py "data/left.mp4"
```

将示例路径替换成自己的原始视频。默认结果在 `runs/` 的独立子目录中。每段视频分别编号。

| 需求 | 操作 |
|---|---|
| 处理多段视频 | 在命令末尾追加视频路径 |
| 只导出 CSV 和运行记录 | 添加 `--no-video` |
| 显存紧张 | 添加 `--batch 1` |
| 新场地对照 | 添加 `--detail-size 960`，改用原模型双尺度补检 |
| 复现上一版 | 添加 `--fast`，默认关闭人员过滤 |
| 查看全部参数 | `python mono_track.py --help` |

## 项目结构

| 路径 | 维护内容 |
|---|---|
| [mono_track.py](mono_track.py) | 命令行入口、批量推理与输出 |
| [rock_tracker.py](rock_tracker.py) | 检测框融合、人员过滤、ByteTrack 和编号接续 |
| [motion.py](motion.py) | 时间戳、像素速度、分段统计 |
| [training/](training/) | 数据合并、远处目标补标和常规训练 |
| [experiments/](experiments/) | 专项数据构建、微调、预测缓存和复核 |
| [tests/](tests/) | 离线单元测试 |
| [legacy/](legacy/) | 早期双目测距和预测代码，独立于当前主程序 |

## 验证与维护

```powershell
python -m unittest discover -s tests -v
```

测试不加载权重，不需要显卡或视频。修改跟踪逻辑时请补充对应测试。仅跟踪当前推理所需的三份权重。训练素材、中间检查点、输出、缓存和本地配置默认不提交。更换模型后需同步更新权重清单与复核记录。

在同场地三段未参与专项微调的视频中，对 96 个远处参考点进行开发抽查，原版命中 36 个，新版命中 76 个。结果按同帧中心距离不超过 12 像素计算。遮挡和球类干扰仍可能导致漏检、误检或编号变化。单目程序只提供图像坐标观测，不输出真实距离、未来落点或预警等级。
