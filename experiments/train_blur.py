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
    # 独立保留原数据集，额外复制模糊模拟的试验同帧和偏小目标的取景。
    import shutil
    src=d/'data'
    target=d/'blur_data'
    shutil.copytree(src,target,ignore=shutil.ignore_patterns("*.cache"))
    for img in sorted((src/'train/images').glob('angle*.jpg')):
        array=cv2.imdecode(np.fromfile(img,dtype='uint8'),1)
        label=src/'train/labels'/(img.stem+'.txt')
        rows=label.read_text().splitlines()
        if rows and all(float(r.split()[1])>0.65 for r in rows): continue
        blur=cv2.GaussianBlur(array,(9,9),1.7)
        cv2.imencode('.jpg',blur,[1,93])[1].tofile(target/'train/images'/('blur_'+img.name))
        shutil.copyfile(label,target/'train/labels'/('blur_'+label.name))
    model=YOLO(str(code/'weights/best.pt'))
    model.train(data=str(target/'data.yaml'),imgsz=640,epochs=12,batch=8,workers=0,device='0',
        seed=87,amp=False,freeze=7,optimizer='AdamW',lr0=.00045,lrf=.2,
        cos_lr=True,warmup_epochs=1,warmup_bias_lr=.00025,weight_decay=.0005,
        hsv_h=.012,hsv_s=.28,hsv_v=.35,degrees=8.,translate=.12,
        scale=.35,fliplr=.5,flipud=0.,mosaic=.15,mixup=0.,close_mosaic=4,
        save_period=-1,project=str(d),name='focus',exist_ok=False,plots=False,verbose=False)
    print(model.trainer.best)
if __name__=='__main__':main()
