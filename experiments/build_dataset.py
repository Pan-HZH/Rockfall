from pathlib import Path
from collections import Counter
import sys, os, csv, json, hashlib, random, shutil

from paths import code, work, ref, clips, old, d
import cv2
import numpy as np

from collections import defaultdict
labels=defaultdict(dict)
for line in Path(__file__).with_name('训练补充框.txt').read_text(encoding='utf8').splitlines():
 if not line or line.startswith('#'):continue
 a=list(map(int,line.split()))
 if a[0]>10000:vid=str(a[0]);continue
 assert len(a)%4==1
 labels[vid][a[0]]=[a[j:j+4] for j in range(1,len(a),4)]
def sourceframes(path,marks):
 cap=cv2.VideoCapture(str(path));i=0
 while i<=max(marks):
    ok,im=cap.read()
    if not ok:raise RuntimeError(f'{path} frame {i}')
    if i in marks:yield i,im,marks[i]
    i+=1
 cap.release()

from training.merge_bvn_aug import scan
out=d/'data'
for split in ('train','val'):
 for name in ('images','labels'):
    (out/split/name).mkdir(parents=True,exist_ok=False)
seen=set()
manifest=[]
rng=random.Random(87)
def img(key,src,frame,arr,boxes):
    h,w=arr.shape[:2]
    target=out/'train'/'images'/f'{key}.jpg'
    ok,enc=cv2.imencode('.jpg',arr,[1,96]);assert ok
    ck=hashlib.sha256(enc).hexdigest()
    if ck in seen:return
    seen.add(ck)
    enc.tofile(target)
    lines=[]
    for x,y,ww,hh in boxes:
        x1=max(0,x-ww*.57);x2=min(w,x+ww*.57)
        y1=max(0,y-hh*.57);y2=min(h,y+hh*.57)
        assert x2>x1 and y2>y1
        lines.append(f'0 {(x1+x2)/(2*w):.7f} {(y1+y2)/(2*h):.7f} {(x2-x1)/w:.7f} {(y2-y1)/h:.7f}')
    (out/'train/labels'/f'{key}.txt').write_text(''.join(s+'\n' for s in lines),encoding='ascii')
    manifest.append(('train',key,src,frame,len(boxes),ck))
for v,ann in labels.items():
    p=next(clips.glob(f'*left*_{v}.mp4'))
    for n,im,boxes in sourceframes(p,ann):
        img(f'angle_{v}_{n:04d}',p,n,im,boxes)
for k,p in enumerate([ref/'bvn_basketball'/f'video_left_{name}.mp4' for name in (3,4,5,11)]+[ref/'cz_camera/video_left_1.mp4']):
    cap=cv2.VideoCapture(str(p));n=int(cap.get(7));cap.release()
    for f,im,_ in sourceframes(p,{int(n*r):[] for r in (.18,.40,.55,.65,.73,.79,.84,.92)}):
        img(f'negative_{k}_{f:04d}',p,f,im,[])
samples,issues=scan([old/'datasets/bvn_aug'])
held={hashlib.sha256(f.read_bytes()).hexdigest() for f in (ref/'datasets/bvn/images/test').glob('*.jpg')}
bad={s[-1] for s in issues if s[0]=='同图标注冲突'}
items=[(k,s) for k,s in samples.items() if k not in held and s.image not in bad and s.image.stem.startswith(('bvn_','v1_','v5_','v1t_'))]
for split in ['val','train']:
    subset=[a for a in items if a[1].split==split]
    if split=='train':subset=rng.sample(subset,200)
    for ck,s in subset:
        assert ck not in seen
        seen.add(ck)
        name='old_'+ck[:20]
        shutil.copyfile(s.image,out/split/'images'/(name+s.image.suffix))
        (out/split/'labels'/(name+'.txt')).write_text(''.join(line+'\n' for line in s.boxes),encoding='ascii')
        manifest.append((split,name,s.image,'',len(s.boxes),ck))
(out/'data.yaml').write_text('train: train/images\nval: val/images\nnames: [rockfall]\n',encoding='utf8')
with (d/'来源清单.csv').open('w',encoding='utf-8-sig',newline='') as h:
    wr=csv.writer(h);wr.writerow(('split','name','source','frame','n_boxes','sha256'));wr.writerows(manifest)
print(Counter((s,k.split('_')[0]) for s,k,*_ in manifest))
print('Manual boxes',sum(len(b) for a in labels.values() for b in a.values()))
