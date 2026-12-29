from pathlib import Path
from collections import Counter
import sys, os, csv, json, hashlib, random, shutil

from paths import code, work, ref, clips, old, d
import cv2
import numpy as np


from ultralytics import YOLO
sources=sorted(clips.glob("video_left*"))+sorted(ref.rglob("video_left*.mp4"))
def runset(model, frames):
    return [[r.boxes.data[:,:5].cpu().tolist() for r in model.predict(frames,imgsz=size,batch=len(frames),conf=.05,classes=[0],device=0,verbose=False)] for size in (640,960)]
def main():
    where=sys.argv[1] if len(sys.argv)>1 else "focus"
    path=d/where/"weights"/"last.pt"
    output=work/(where+"pred")
    output.mkdir(exist_ok=True)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    saved=output/"hash.txt"
    if saved.exists() and saved.read_text()!=digest: raise ValueError("cache mismatch")
    saved.write_text(digest)
    model=YOLO(str(path)); print(model.names,flush=True)
    table=json.loads((work/'test4_data.json').read_text())
    for item in table:
        photo=cv2.imdecode(np.fromfile(str(ref/'datasets/bvn/images/test'/item[0]),dtype=np.uint8),cv2.IMREAD_COLOR)
        x,y=runset(model,[photo])
        item[3]=x[0];item[5]=y[0]
    (output/'test4_data.json').write_text(json.dumps(table))
    keys=list(map(int,sys.argv[2:])) or [2,4,1,9,15,6,7,3,5,0]
    for key in keys:
        to=output/f"{key}.json"
        if to.exists():continue
        cap=cv2.VideoCapture(str(sources[key])); allrows=[[],[]]
        while True:
            frames=[]
            for _ in range(8):
                ok,fr=cap.read()
                if not ok:break
                frames.append(fr)
            if not frames:break
            for group,out in zip(runset(model,frames),allrows,strict=True):out.extend(group)
        cap.release()
        assert allrows[0]
        print(key,sources[key].name,len(allrows[0]),[sum(len(a) for a in group) for group in allrows],flush=True)
        to.write_text(json.dumps(allrows))
if __name__=='__main__':main()
