from pathlib import Path
from collections import Counter
import sys, os, csv, json, hashlib, random, shutil

from paths import code, work, ref, clips, old, d
import cv2
import numpy as np


import math
from rock_tracker import overlap,fuse
from collections import defaultdict
points=[]
def mark(video,frame,xs,ys):
 for j,(x,y) in enumerate(zip(xs,ys,strict=True)):
    points.append((str(video),frame+2*j,x,y))
mark(172537,30,[245,252,255,258,260,261,263,265,266,269,270,271,273,274,275,277,277,279,282,283,285,286,289,294],
 [203,207,206,207,207,208,208,207,207,207,207,208,208,209,209,210,211,212,212,213,214,214,215,215])
mark(174820,26,[263,265,268,270,272,275,277,281],[198,197,199,199,198,199,200,199])
mark(174820,100,[250,254,258,262,266,269,272,275],[198,198,197,195,197,198,198,197])
mark(174820,186,[235,238,240,244,251,255,261,266],[195,196,196,195,197,197,196,198])
mark(174820,270,[246,252,254,256,260,264,266,270],[198,199,197,197,198,198,197,199])
mark(174256,182,[232,236,240,246,251,258,265,270],[188,188,188,192,198,198,197,196])
mark(174256,350,[252,254,259,264,271,276,281,285],[195,195,193,193,196,198,198,197])
def extra(video,first,xs,ys):
 for j,(x,y) in enumerate(zip(xs,ys,strict=True)):points.append((str(video),first+j*3,x,y))
extra(172723,22,[217,219,223,228,231,234,236,237],[194,196,195,194,196,199,199,200])
extra(172723,96,[244,253,262,277,286,294,297,301],[202,201,201,200,205,208,207,207])
extra(172723,192,[229,230,234,239,245,249,252,259],[198,197,198,201,200,199,202,205])
extra(172723,296,[218,224,230,239,247,256,265,274],[197,198,199,199,201,201,204,204])
extra(172723,390,[236,243,249,257,265,273,283,294],[199,199,200,202,201,203,204,207])
extra(173611,48,[236,243,249,254,258,260,262,263],[195,194,197,198,195,194,195,196])
extra(173611,88,[294,287,281],[194,190,196])
extra(173611,106,[289,294],[206,204])
extra(173611,327,[280,286,291,295,302],[198,200,201,199,202])
extra(173611,440,[278,281,282,281,282,284,286,286],[197,199,199,199,199,198,200,201])
extra(173611,574,[276,285,293,300,309,318],[196,198,199,201,202,202])
def getcsv(p):
 with p.open(encoding='utf-8-sig',newline='') as s:return list(csv.DictReader(s))
def getruns(n):
 runs={}
 for folder in sorted((work/n).glob('video*')):
    if not (folder/'run.json').exists(): continue
    meta=json.loads((folder/'run.json').read_text())
    key=Path(meta['video']).stem.split('_')[-1]
    if key=='2':key=str(meta['frames'])
    rows=getcsv(folder/'tracks.csv')
    runs[key]=folder,meta,rows
 return runs
def hit(rs,video,frame,x,y,radius=12):
 choices=[(math.hypot(float(row['cx_px'])-x,float(row['cy_px'])-y),row['track_id']) for row in rs[video][2] if int(row['frame'])==frame]
 distance,tid=min(choices,default=(1e6,''))
 return tid if distance<=radius else ''
a=getruns('原版7段')|getruns('原版加测')
b=getruns('桌面版复测')|getruns('增强加测')
def image_metrics(data, enhanced=True,filtered=True,conf=.25):
 result=Counter()
 for name,shape,gt,a,b,c in data:
    pred=fuse([r for r in a if r[4]>=conf],[r for r in c if r[4]>=conf] if enhanced else [],[r for r in b if r[4]>=.25] if filtered else [],shape,Counter()) if enhanced or filtered else [r for r in a if r[4]>=conf]
    unmatched=set(range(len(gt)))
    tp=0
    for p in sorted(pred,key=lambda r:-r[4]):
        scores=[]
        for j in unmatched:
            inter,aa,ab=overlap(p,gt[j]);scores.append((inter/(aa+ab-inter),j))
        score,j=max(scores,default=(0,-1))
        if score>=.5:
            unmatched.remove(j);tp+=1
    result.update(dict(matches=tp,extra=len(pred)-tp,miss=len(unmatched)))
 return result

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def verify(runs):
    videos=list(clips.glob("video_left*.mp4"))+[ref/"bvn_basketball/video_left_2.mp4",ref/"cz_camera/video_left_2.mp4"]
    hashes={digest(p):p for p in videos}
    assert set(hashes)=={m["video_sha256"] for path,m,rows in runs.values()}
    for k,(path,m,rows) in runs.items():
        assert m['frames']==m['expected_frames']
        assert m['observations']==len(rows)
        assert digest(path/'tracks.csv')==m['tracks_sha256']
        assert digest(code/'weights'/m['weights'])==m['weights_sha256']
        assert len(set((row['track_id'],row['frame']) for row in rows))==len(rows)
        assert sum(int(s['observations']) for s in getcsv(path/'segments.csv'))==len(rows)
        for row in rows:
            assert 0<=int(row['frame'])<m['frames']
            assert 0<=int(row['x1'])<int(row['x2'])<=m['size'][0]
            assert 0<=int(row['y1'])<int(row['y2'])<=m['size'][1]
        if 'fast' not in m: continue
        if m['person_weights_sha256']:assert digest(code/'weights/yolov8s.pt')==m['person_weights_sha256']
        assoc=getcsv(path/'associations.csv')
        assert sum(int(r['relinked']) for r in assoc)==m['relinks']
        for row,link in zip(rows,assoc,strict=True):
            assert (row['frame'],row['track_id'])==(link['frame'],link['track_id'])
        cap=cv2.VideoCapture(str(path/'tracked.mp4'))
        count=0
        while True:
            ok,frame=cap.read()
            if not ok:break
            assert list(frame.shape[1::-1])==m['size']
            count+=1
        cap.release()
        assert count==m['frames']
    print('通过',len(runs),'段视频',sum(m["frames"] for path,m,rows in runs.values()),'帧')
def person_rows(runs):
    return sum(float(r['cx_px'])<300 and (58<=int(r['frame'])<=97 or 450<=int(r['frame'])<=474) for r in runs['174256'][2])

c=getruns('最终复测')
out=Path(os.environ.get('ROCKFALL_REVIEW_OUT', work/'复核结果'))
out.mkdir(exist_ok=True, parents=True)
for runs in (a,c):
    verify(runs)
fast=getruns("兼容复测")
assert set(fast)=={'173611','174256'}
for k,(p,m,r) in fast.items():
    assert m['tracks_sha256']==a[k][1]['tracks_sha256']
print('快速模式轨迹哈希一致')
scores={}
for k in sorted(c):
    folder,meta,rows=c[k]
    assert digest(code/'weights'/meta['detail_weights'])==meta['detail_weights_sha256']
    assert meta['video_sha256']==a[k][1]['video_sha256']
    selected=[p for p in points if p[0]==k]
    scores[k]=[sum(bool(hit(r,*p)) for p in selected) for r in (a,c)]+[len(selected)]
    print(k,meta["frames"],meta["observations"],scores[k],'relink',meta["relinks"],meta['processing_fps'])
print("人员",person_rows(a),person_rows(c))
with (out/'小目标抽查.csv').open('w',encoding='utf-8-sig',newline='') as f:
    wr=csv.writer(f)
    wr.writerow(['视频','视频参与专项微调','帧号_从0起','参考中心x','参考中心y','原版命中ID','新版命中ID'])
    for p in sorted(points):
        wr.writerow([c[p[0]][1]['video'],'是' if p[0] in ('174820','174256') else '否',*p[1:],hit(a,*p),hit(c,*p)])
with (out/'逐视频汇总.csv').open('w',encoding='utf-8-sig',newline='') as f:
    wr=csv.writer(f)
    wr.writerow(['视频','视频哈希','帧数','原版记录数','新版记录数','原版ID数','新版ID数','接续次数','原版命中','新版命中','抽查点数','新版处理帧率','新输出目录'])
    for k,(folder,m,r) in sorted(c.items()):
        wr.writerow([m['video'],m['video_sha256'],m['frames'],len(a[k][2]),len(r),len({q['track_id'] for q in a[k][2]}),len({q['track_id'] for q in r}),m['relinks'],*scores[k],m['processing_fps'],str(folder)])
data=json.loads((work/'focuspred/test4_data.json').read_text())
original=json.loads((work/'test4_data.json').read_text())
assert [o[0] for o in original]==[s[0] for s in data]
hybrid=[[name,shape,gt,base,people,s[3]] for (name,shape,gt,base,people,detail),s in zip(original,data)]
for conf in (.25,.35,.4):
    print("test4",conf,image_metrics(original,False,False,conf),image_metrics(hybrid,True,True,conf))
print('平均处理帧率',sum(m['frames'] for _,m,r in c.values())/sum(m['processing_seconds'] for _,m,r in c.values()))

import base64
panels=[
('172723',[37,102],(120,100,420,260),'模糊画面中的远处石块','本次未用这段视频微调。对照两次滚动，观察右列石块周围的框。'),
('174256',[61,87,455],(25,50,440,268),'人员活动范围','原版给人体局部编了号。第 455 帧右侧停下的石块应保留。'),
('173611',[350,384],(270,125,600,290),'短时遮挡后接回编号','本次未用这段视频微调。浅色石块向右滚动。原版从 #17 换为 #34，新版前后都是 #6。'),
('173611',[499,535],(278,125,616,294),'两块石头重叠后再分开','观察右列。滚动的浅色石块为 #7，停在下方的深色石块为 #3。第 508 帧后，#7 有 18 帧未输出。'),
('174256',[373,391],(230,118,562,284),'近景石块挡住后方目标','原版浅色石块从 #52 换到 #62。新版前后为 #5。本片参与微调。'),
('173523',[50,110],(200,102,555,280),'深色石块再次出现','原版深色目标的 #2 和 #8 在新版对应 #1。本片参与微调。'),
('172723',[22],(120,100,420,260),'仍然会漏检','刚释放的目标靠近人手、边缘模糊，仍有漏检。'),
('154',[80],(120,120,550,335),'无落石场景仍有误框','test4.0 篮球素材。背景和球可能被框成石块，不能直接按框数计落石。')]
def draw_pair(k,f,crop):
    x,y,x2,y2=crop
    path=ref/'bvn_basketball/video_left_2.mp4' if k=='154' else clips/c[k][1]['video']
    cap=cv2.VideoCapture(str(path));cap.set(1,f);ok,frame=cap.read();cap.release()
    assert ok
    tile=cv2.resize(frame[y:y2,x:x2],None,fx=2,fy=2,interpolation=cv2.INTER_LINEAR)
    src=base64.b64encode(cv2.imencode('.jpg',tile,[1,95])[1]).decode()
    w,h=x2-x,y2-y
    html=f'<div class="label">{k if k!="154" else "bvn_basketball"}　·　第 {f} 帧</div><div class="row">'
    for runs,color,label in [(a,'#ffb74e','原版'),(c,'#4dffce','新版')]:
        html+=f'<svg viewBox="0 0 {w} {h}" aria-label="{label}第{f}帧"><image width="{w}" height="{h}" href="data:image/jpeg;base64,{src}"/><text x="7" y="15" fill="{color}">{label}</text>'
        for row in runs[k][2]:
            if int(row["frame"])!=f:continue
            left,top,right,bottom=[int(row[t])-o for t,o in zip(('x1','y1','x2','y2'),(x,y,x,y))]
            if right<=0 or left>=w or bottom<=0 or top>=h:continue
            html+=f'<rect x="{left}" y="{top}" width="{right-left}" height="{bottom-top}" stroke="{color}" stroke-width="1.6" fill="none"/><text x="{max(2,min(left,w-28))}" y="{max(12,top-4)}" fill="{color}">#{row["track_id"]}</text>'
        html+='</svg>'
    return html+'</div>'
page="""<!DOCTYPE html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>单目落石检测对照</title><style>
body{max-width:1120px;padding:14px 3%;margin:auto;background:#f4f6fa;color:#13293a;font:16px/1.6 "Microsoft YaHei",sans-serif} h1{margin-bottom:6px}h2{font-size:21px;margin:0}p{margin:6px 0 15px}section{padding:20px;margin:20px 0;border:1px solid #e1e6ea;border-radius:12px;background:white} .label{color:#466279;font-size:14px;margin:10px 0 4px}.row{display:grid;grid-template-columns:1fr 1fr;gap:7px}svg{width:100%;border-radius:5px} text{font-weight:bold;font-size:11px;stroke:#142432;stroke-width:2.5px;paint-order:stroke fill} @media(max-width:680px){.row{grid-template-columns:1fr}section{padding:10px}h1{font-size:23px}}
</style><h1>单目落石检测 · 同帧对照</h1><p>橙色为原版，青色为新版。使用同一原始帧局部，按各自 tracks.csv 叠加实际输出框和编号。帧号从 0 开始。只比较同一列内的编号连续性。</p>"""
for k,fs,crop,name,desc in panels:
    page+=f'<section><h2>{name}</h2><p>{desc}</p>'+''.join(draw_pair(k,f,crop) for f in fs)+'</section>'
(out/'同帧对照.html').write_text(page+'</html>',encoding='utf-8')
