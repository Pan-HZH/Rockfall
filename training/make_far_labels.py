"""从指定目标最早几帧回推候选框，仅生成供人工复核的独立副本。"""
import argparse
import csv
import hashlib
import heapq
import json
from pathlib import Path

import cv2
import numpy as np


def check_source(video, csv_path):
    """有运行记录时逐一核对原视频和轨迹，防止不同视频的同名 ID 混用。"""
    record = csv_path.with_name("run.json")
    if not record.exists():
        print("旧版结果缺少 run.json，无法校验，请确认 CSV 与原视频对应。")
        return
    meta = json.loads(record.read_text(encoding="utf-8-sig"))
    for file, key in ((video, "video_sha256"), (csv_path, "tracks_sha256")):
        if key not in meta:
            raise ValueError(f"运行记录缺少 {key}，请使用完整的运行目录。")
        with file.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != meta[key]:
            raise ValueError(f"{file.name} 与该次运行记录不一致，请核对原视频和 tracks.csv。")


def earliest(csv_path, tid):
    """即使 CSV 未按帧排序，也只保留指定 ID 最早的六次观测。"""
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        required = {"track_id", "frame", "cx_px", "cy_px", "x1", "y1", "x2", "y2"}
        missing = required.difference(rows.fieldnames or ())
        if missing:
            raise ValueError(f"CSV 缺少列 {sorted(missing)}")
        matches = (r for r in rows if int(r["track_id"]) == tid)
        track = heapq.nsmallest(6, matches, key=lambda r: int(r["frame"]))
    if len(track) < 6:
        raise ValueError("此编号少于 6 次观测，不宜回推")
    fs = np.array([int(r["frame"]) for r in track])
    if not np.all(np.isin(np.diff(fs), (1, 2))) or fs[0] <= 0:
        raise ValueError("起始帧号重复、间隔过大或没有更早帧可补")
    xy = np.array([[float(r["cx_px"]), float(r["cy_px"])] for r in track])
    dims = np.array([[int(r["x2"]) - int(r["x1"]), int(r["y2"]) - int(r["y1"])]
                     for r in track])
    if not np.isfinite(xy).all() or np.any(dims <= 0):
        raise ValueError("目标坐标或框尺寸无效")
    return fs, xy, dims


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
    try:
        check_source(args.video, args.csv)
        fs, xy, dims = earliest(args.csv, args.id)
    except (TypeError, OSError, ValueError) as exc:
        p.error(str(exc))
    slope, start = np.linalg.lstsq(np.column_stack((fs - fs[0], np.ones(len(fs)))),
                                   xy, rcond=None)[0]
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
