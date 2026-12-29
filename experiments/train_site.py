from pathlib import Path
from collections import Counter
import sys, os, csv, json, hashlib, random, shutil

from paths import code, work, ref, clips, old, d
import cv2
import numpy as np


def main():
    import polars
    import torch
    from ultralytics import YOLO
    if not torch.cuda.is_available():
        raise RuntimeError("该实验使用现有 yolov8 环境和 CUDA 显卡")
    model=YOLO(str(code/'weights/best.pt'))
    model.train(data=str(d/'data/data.yaml'),imgsz=640,epochs=10,batch=8,workers=0,device='0',
        seed=87,amp=False,freeze=10,optimizer='AdamW',lr0=.00025,lrf=.2,
        cos_lr=True,warmup_epochs=1,warmup_bias_lr=.00025,weight_decay=.0005,
        hsv_h=.012,hsv_s=.28,hsv_v=.35,degrees=8.,translate=.12,
        scale=.35,fliplr=.5,flipud=0.,mosaic=.35,mixup=0.,close_mosaic=3,
        save_period=3,project=str(d),name='site',exist_ok=False,plots=False,verbose=False)
    print(model.trainer.best)
if __name__=='__main__':main()
