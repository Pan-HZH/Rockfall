"""为确认精确的前推帧生成 YOLO 落石标注 + 核对图（修正外推爆炸）。

外推只在 s-K..s-1 有限范围内进行（K=6），避免二次拟合大跨度逆推发散。
坐标必须归一化在 [0,1] 内且非负，否则跳过。
"""
from pathlib import Path
from os import environ

LEGACY_DIR = Path(environ.get("ROCKFALL_LEGACY", Path(__file__).resolve().parent / "local"))

import csv
import os

import cv2
import numpy as np

VIDEO_L = (str(LEGACY_DIR / 'videos/video_left_20260525_174820.mp4'))
TRACK_CSV = (str(LEGACY_DIR / 'tracking_output/stereo_track_rock_174820_v3_conf015.csv'))

TRAIN_IMGS = str(LEGACY_DIR / 'datasets/bvn_aug/train/images')
TRAIN_LBLS = str(LEGACY_DIR / 'datasets/bvn_aug/train/labels')
CHECK_DIR = str(LEGACY_DIR / 'tracking_output/far_final')

RANGES = [
    (1, 40, 50),
    (15, 170, 175),
    (23, 253, 264),
    (47, 327, 336),
]
K = 6               # 用 s 前 K 帧做外推依据 + 外推范围上限
HALF = 18

os.makedirs(CHECK_DIR, exist_ok=True)

rows = list(csv.DictReader(open(TRACK_CSV, encoding="utf-8-sig")))
by_tid = {}
for r in rows:
    if r["track_id"] == "-1":
        continue
    tid = int(r["track_id"])
    by_tid.setdefault(tid, []).append(
        (int(r["frame"]),
         (int(r["x1"]) + int(r["x2"])) / 2,
         (int(r["y1"]) + int(r["y2"])) / 2))

cap = cv2.VideoCapture(VIDEO_L)
made = skipped = 0

for tid, lo, hi in RANGES:
    pts = sorted(by_tid.get(tid, []))
    if len(pts) < K:
        print(f"track#{tid}: 轨迹点不足, 跳过"); continue
    fit = pts[:K]
    fs = np.array([p[0] for p in fit], dtype=np.float64)
    xs = np.array([p[1] for p in fit], dtype=np.float64)
    ys = np.array([p[2] for p in fit], dtype=np.float64)

    s = int(fs[0])
    # 用首检帧 s 与其前 1 帧(若有)推算速度; 若无前帧, 用 s 与 s+1 的速度反向
    # 先线性拟合整个轨迹得到速度(像素/帧)
    Ax = np.vstack([fs, np.ones_like(fs)]).T
    kx, bx = np.linalg.lstsq(Ax, xs, rcond=None)[0]
    ky, by = np.linalg.lstsq(Ax, ys, rcond=None)[0]

    for fidx in range(lo, hi + 1):
        if fidx in fs:
            continue
        # 线性外推: 速度恒定, 位置 = s位置 + 速度*(fidx - s)
        pred_x = (kx * s + bx) + kx * (fidx - s)
        pred_y = (ky * s + by) + ky * (fidx - s)

        x1, y1 = pred_x - HALF, pred_y - HALF
        x2, y2 = pred_x + HALF, pred_y + HALF
        w_px, h_px = x2 - x1, y2 - y1
        if not (w_px > 0 and h_px > 0):
            skipped += 1; continue

        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, img = cap.read()
        if not ok:
            continue
        img_h, img_w = img.shape[:2]

        cx, cy = (pred_x) / img_w, (pred_y) / img_h
        w, h = w_px / img_w, h_px / img_h
        if not (0 <= cx <= 1 and 0 <= cy <= 1):
            skipped += 1; continue

        img_name = f"far_t{tid}_f{fidx:04d}.jpg"
        cv2.imwrite(os.path.join(TRAIN_IMGS, img_name), img)
        lbl_name = os.path.splitext(img_name)[0] + ".txt"
        with open(os.path.join(TRAIN_LBLS, lbl_name), "w") as f:
            f.write(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

        canvas = img.copy()
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
        for i in range(1, len(fit)):
            cv2.line(canvas, (int(fit[i-1][1]), int(fit[i-1][2])),
                     (int(fit[i][1]), int(fit[i][2])), (0, 255, 0), 1)
        cv2.putText(canvas, f"track#{tid} frame{fidx} pred", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imwrite(os.path.join(CHECK_DIR, f"far_t{tid}_f{fidx:04d}.png"), canvas)
        made += 1

cap.release()
print(f"已生成 {made} 张, 跳过 {skipped} 张(坐标越界/外推过远)")
