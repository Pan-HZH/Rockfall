"""从指定目标最早几帧回推候选框，仅生成供人工复核的独立副本。"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path, help="生成 tracks.csv 时使用的同一原视频")
    p.add_argument("csv", type=Path, help="mono_track.py 输出的 tracks.csv")
    p.add_argument("--id", type=int, required=True, help="待补标的 track_id")
    p.add_argument("--frames", type=int, default=6, help="向前补标 1～6 帧")
    p.add_argument("--out", type=Path, required=True, help="新的待审核目录")
    args = p.parse_args()
    if not 1 <= args.frames <= 6:
        p.error("向前补标限制在 1～6 帧内")
    if args.out.exists():
        p.error("待审核目录已存在，请另选目录")
    if not args.csv.is_file() or not args.video.is_file():
        p.error("请检查视频和 CSV 路径")
    with args.csv.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    track = sorted((r for r in rows if int(r["track_id"]) == args.id),
                   key=lambda r: int(r["frame"]))[:6]
    if len(track) < 6:
        p.error("此编号少于 6 次观测，不宜回推")
    fs = np.array([int(r["frame"]) for r in track])
    if np.any(np.diff(fs) > 2) or fs[0] <= 0:
        p.error("起始观测不连续或没有更早帧可补")
    xy = np.array([[float(r["cx_px"]), float(r["cy_px"])] for r in track])
    slope, start = np.linalg.lstsq(np.column_stack((fs - fs[0], np.ones(len(fs)))),
                                   xy, rcond=None)[0]
    dims = np.array([[int(r["x2"]) - int(r["x1"]), int(r["y2"]) - int(r["y1"])]
                     for r in track])
    half_w, half_h = np.median(dims, axis=0) / 2
    first = max(0, int(fs[0]) - args.frames)
    cap = cv2.VideoCapture(str(args.video))
    made = 0
    try:
        if not cap.isOpened() or (first and not cap.set(cv2.CAP_PROP_POS_FRAMES, first)):
            p.error("不能打开视频或定位到指定帧")
        for folder in ("images", "labels", "preview"):
            (args.out / folder).mkdir(parents=True)
        for frame in range(first, int(fs[0])):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"原视频无法读取第 {frame} 帧")
            h, w = image.shape[:2]
            cx, cy = start + slope * (frame - fs[0])
            x1, y1 = max(0, round(cx - half_w)), max(0, round(cy - half_h))
            x2, y2 = min(w, round(cx + half_w)), min(h, round(cy + half_h))
            if x2 <= x1 or y2 <= y1:
                continue
            stem = f"{args.video.stem}_id{args.id}_f{frame:06d}"
            label = (f"0 {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} "
                     f"{(x2-x1)/w:.8f} {(y2-y1)/h:.8f}\n")
            for folder in ("images", "preview"):
                if folder == "preview":
                    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 140, 255), 2)
                encoded, data = cv2.imencode(".jpg", image)
                if not encoded:
                    raise OSError("图片编码失败")
                data.tofile(args.out / folder / (stem + ".jpg"))
            (args.out / "labels" / (stem + ".txt")).write_text(label, encoding="ascii")
            made += 1
    finally:
        cap.release()
    print(f"生成 {made} 张候选图。请逐张核框并补齐同帧的其他目标，再用于训练。")


if __name__ == "__main__":
    main()
