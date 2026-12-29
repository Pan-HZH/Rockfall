"""实验数据在本地保存，使用环境变量覆盖各输入和输出目录。"""
import os
import sys
import sysconfig
from pathlib import Path

if sysconfig.get_platform() == "win-amd64":
    os.environ.setdefault("PROCESSOR_ARCHITECTURE", "AMD64")
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

code = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(code))
work = Path(os.environ.get("ROCKFALL_WORK", code / "experiments/local")).resolve()
ref = Path(os.environ.get("ROCKFALL_REFERENCE", work / "test4.0")).resolve()
clips = Path(os.environ.get("ROCKFALL_CLIPS", work / "rock")).resolve()
old = Path(os.environ.get("ROCKFALL_DATA_ROOT", work / "yolo-rock")).resolve()
d = work / "专项实验"
