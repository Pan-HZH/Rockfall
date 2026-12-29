"""单路落石检测与二维跟踪，支持顺序批处理，不外推未来轨迹。"""
import argparse
import csv
import hashlib
import json
import math
import os
import time
from collections import Counter
from datetime import datetime
from itertools import chain, islice
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
import cv2
import numpy as np

from rock_tracker import RockTracker, fuse
from motion import FrameClock, SEGMENT_FIELDS, TrackHistory

ROOT = Path(__file__).resolve().parent
FIELDS = ("frame", "time_s", "track_id", "x1", "y1", "x2", "y2", "conf",
          "cx_px", "cy_px", "speed_px_s")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_frames(cap, clock):
    """解码时立即读对应时间戳，不能在整批解码后再取。"""
    size = None
    index = 0
    while True:
        ok, image = cap.read()
        if not ok:
            if index == 0:
                raise ValueError("无法读取视频首帧，请检查路径和编码。")
            return
        if size is None:
            size = image.shape[:2]
        elif image.shape[:2] != size:
            raise ValueError(f"第 {index} 帧分辨率改变，请先把视频分段。")
        yield index, clock.advance(cap.get(cv2.CAP_PROP_POS_MSEC)), image
        index += 1


def batches(frames, batch_size):
    while batch := list(islice(frames, batch_size)):
        yield batch


def detect_candidates(model, people, detail, frames, args, stats):
    """主检测与小目标补检都返回原图坐标。只有落石候选所在帧需要做人员识别。"""
    opts = dict(classes=[0], device=args.device, verbose=False)
    if args.fp16:
        opts["quantize"] = 16

    def predict(net, images, size, conf):
        results = net.predict(images, batch=len(images), imgsz=size, conf=conf, **opts)
        return [r.boxes.data[:, :5].cpu().tolist() for r in results]

    main = predict(model, frames, 640, args.conf)
    extra = (predict(detail, frames, args.detail_size, args.conf)
             if args.detail_size else [()] * len(frames))
    persons = {}
    if people is not None:
        active = [i for i in range(len(frames)) if main[i] or extra[i]]
        if active:
            human = predict(people, [frames[i] for i in active], 640, .25)
            persons = dict(zip(active, human, strict=True))
    return [fuse(a, b, persons.get(i, ()), frames[i].shape, stats)
            for i, (a, b) in enumerate(zip(main, extra, strict=True))]


def track_candidates(tracker, index, detections, shape, links, stats):
    for tid, raw, box, linked in tracker.update(index, detections, shape):
        x1, y1, x2, y2 = map(round, box[:4])
        links.writerow((index, tid, raw, int(linked)))
        if linked:
            stats["relinks"] += 1
        yield tid, (x1, y1, x2, y2), round(box[4], 4), (x1+x2)/2, (y1+y2)/2


def infer_batch(model, people, frames, args):
    """同一路视频的一组连续画面共用一个 ByteTrack，空帧也参与更新。"""
    options = dict(imgsz=640, classes=[0], device=args.device, verbose=False)
    if args.fp16:
        options["quantize"] = 16
    results = model.track(frames, persist=True, tracker="bytetrack.yaml",
                          batch=len(frames), conf=args.conf, **options)
    boxes = [r.boxes.cpu() if r.boxes is not None and r.boxes.id is not None else None
             for r in results]
    persons = {}
    if people is not None:
        # 只在存在落石跟踪框的帧上启动第二个模型，按原批次下标映射回来。
        indices = [i for i, box in enumerate(boxes) if box is not None]
        if indices:
            detections = people.predict([frames[i] for i in indices], conf=0.25,
                                        batch=len(indices), **options)
            persons = {i: r.boxes.xyxy.cpu().tolist()
                       for i, r in zip(indices, detections, strict=True)}
    return [(box, persons.get(i, ())) for i, box in enumerate(boxes)]


def observations(boxes, persons, stats):
    if boxes is None:
        return
    for tid, rect, score in zip(boxes.id.tolist(), boxes.xyxy.tolist(),
                                boxes.conf.tolist(), strict=True):
        x1, y1, x2, y2 = map(round, rect)
        if x2 <= x1 or y2 <= y1:
            stats["invalid_boxes"] += 1
            continue
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if any(a <= cx <= c and b <= cy <= d for a, b, c, d in persons):
            stats["person_filtered"] += 1
            continue
        yield int(tid), (x1, y1, x2, y2), round(score, 4), cx, cy


def draw(frame, row, history):
    tid = row["track_id"]
    color = ((57, 228, 255), (255, 186, 55), (108, 229, 114), (212, 114, 255))[tid % 4]
    if len(history) >= 2:
        line = np.asarray([(round(x), round(y)) for _, x, y in history], dtype=np.int32)
        cv2.polylines(frame, [line], False, color, 2, cv2.LINE_AA)
    x1, y1, x2, y2 = (row[key] for key in ("x1", "y1", "x2", "y2"))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    text = f"#{tid}  {row['conf']:.2f}"
    if row["speed_px_s"] != "":
        text += f"  {row['speed_px_s']:.0f} px/s"
    anchor = (max(0, min(x1, frame.shape[1] - 196)), max(17, y1 - 5))
    for pen, width in [((20, 20, 20), 3), (color, 1)]:
        cv2.putText(frame, text, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.53, pen, width, cv2.LINE_AA)


def process(batch_iter, model, people, detail, args, folder, fps, writer):
    tracker = None if args.fast else RockTracker(fps, args.conf, args.start_conf)
    stats = Counter(frames=0, observations=0, person_filtered=0, invalid_boxes=0,
                    duplicates_removed=0, detail_selected=0, relinks=0)
    with (folder / "tracks.csv").open("w", newline="", encoding="utf-8-sig") as tracks, \
            (folder / "segments.csv").open("w", newline="", encoding="utf-8-sig") as segments, \
            (folder / "associations.csv").open("w", newline="", encoding="utf-8-sig") as assoc:
        links = csv.writer(assoc)
        links.writerow(("frame", "track_id", "bytetrack_id", "relinked"))
        table = csv.DictWriter(tracks, fieldnames=FIELDS)
        table.writeheader()
        summary = csv.writer(segments)
        summary.writerow(SEGMENT_FIELDS)
        history = TrackHistory(fps, summary.writerow)
        for batch in batch_iter:
            frames = [frame for _, _, frame in batch]
            results = (infer_batch(model, people, frames, args) if args.fast
                       else detect_candidates(model, people, detail, frames, args, stats))
            for (index, t, frame), result in zip(batch, results, strict=True):
                history.expire(t)
                items = (observations(*result, stats) if args.fast else
                         track_candidates(tracker, index, result, frame.shape, links, stats))
                for tid, rect, score, cx, cy in items:
                    if args.fast:
                        links.writerow((index, tid, tid, 0))
                    speed, trail = history.record(tid, index, t, cx, cy, score)
                    row = dict(zip(FIELDS, (index, round(t, 6), tid, *rect, score, cx, cy, speed),
                                   strict=True))
                    table.writerow(row)
                    stats["observations"] += 1
                    if writer is not None:
                        draw(frame, row, trail)
                if writer is not None:
                    writer.write(frame)
                stats["frames"] += 1
        history.expire()
    return stats


def run(args):
    for path in (*args.videos, args.weights, args.person_weights, args.detail_weights):
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"找不到文件：{path}")
    try:
        import lap  # noqa: F401  ByteTrack 依赖，避免运行时联网安装
    except ImportError as exc:
        raise RuntimeError("缺少 lap，请切换到 yolov8 环境或安装 requirements.txt。") from exc
    import torch
    from ultralytics import YOLO

    gpu = args.device != "cpu" and torch.cuda.is_available()
    if args.fp16 and not gpu:
        raise ValueError("--fp16 需要 CUDA 显卡。")
    batch_size = args.batch or (8 if gpu else 1)
    model = YOLO(str(args.weights))
    if model.task != "detect" or len(model.names) != 1 or 0 not in model.names:
        raise ValueError("请使用类别 0 为落石的单类别检测模型。")
    detail = model
    if args.detail_weights:
        detail = YOLO(str(args.detail_weights))
        if detail.task != "detect" or detail.names.get(0) != "rockfall":
            raise ValueError("专项补检模型的类别 0 应为 rockfall。")
    people = YOLO(str(args.person_weights)) if args.person_weights else None
    if people is not None and (people.task != "detect" or people.names.get(0) != "person"):
        raise ValueError("行人模型的类别 0 应为 person。")

    folders = []
    for video in args.videos:
        # 同一路逐批保持 ID，不同视频只复用网络，每次重置跟踪器及编号。
        if args.fast and model.predictor is not None:
            for tracker in model.predictor.trackers:
                tracker.reset()
        print(f"正在处理 {video.name}", flush=True)
        folders.append(run_video(video, model, people, detail, args, batch_size))
    return folders


def run_video(video, model, people, detail, args, batch_size):
    import ultralytics

    cap = cv2.VideoCapture(str(video))
    writer = None
    try:
        if not cap.isOpened():
            raise ValueError("无法打开视频，请检查文件格式和路径。")
        fps = cap.get(cv2.CAP_PROP_FPS)
        clock = FrameClock(fps)
        expected = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        expected = round(expected) if math.isfinite(expected) and expected > 0 else None
        stream = read_frames(cap, clock)
        first = next(stream)
        size = first[2].shape[1], first[2].shape[0]
        folder = args.out / (video.stem + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        pending = folder.with_name(folder.name + ".partial")
        pending.mkdir(parents=True, exist_ok=False)
        if not args.no_video:
            writer = cv2.VideoWriter(str(pending / "tracked.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            if not writer.isOpened():
                raise RuntimeError("无法创建 MP4，可用 --no-video 仅导出数据。")
        print(f"输入 {size[0]}×{size[1]}，{fps:.3f} fps，每批 {batch_size} 帧。", flush=True)
        start = time.perf_counter()
        batch_iter = batches(chain((first,), stream), batch_size)
        stats = process(batch_iter, model, people, detail, args, pending, fps, writer)
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    elapsed = time.perf_counter() - start
    if expected and stats["frames"] != expected:
        print(f"注意：视频声明 {expected} 帧，实际读到 {stats['frames']} 帧，请检查有无截断。")
    metadata = {
        "video": video.name, "video_sha256": sha256(video),
        "tracks_sha256": sha256(pending / "tracks.csv"),
        "weights": args.weights.name, "weights_sha256": sha256(args.weights),
        "person_weights_sha256": sha256(args.person_weights) if people is not None else None,
        "device": str(model.predictor.device), "ultralytics": ultralytics.__version__,
        "batch": batch_size, "fp16": bool(model.predictor.model.fp16), "conf": args.conf,
        "tracker": "bytetrack.yaml" if args.fast else "ByteTrack + StableIDs",
        "imgsz": 640, "detail_size": args.detail_size, "fast": args.fast,
        "detail_weights": args.detail_weights.name if args.detail_weights else None,
        "detail_weights_sha256": sha256(args.detail_weights) if args.detail_weights else None,
        "new_track_thresh": args.start_conf if not args.fast else None,
        "fps": fps, "size": size, "expected_frames": expected, "timestamp_fallbacks": clock.fallbacks,
        **stats, "processing_seconds": round(elapsed, 3), "processing_fps": round(stats["frames"] / elapsed, 2),
    }
    (pending / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    pending.rename(folder)
    print(f"已处理 {stats['frames']} 帧，记录 {stats['observations']} 个目标框，"
          f"处理速度 {metadata['processing_fps']} 帧/秒。输出至 {folder}")
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", type=Path, nargs="+", help="一个或多个原始视频，分别输出，编号独立")
    parser.add_argument("--weights", type=Path, help="自选主模型，默认使用 best.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "runs", help="输出根目录")
    parser.add_argument("--conf", type=float, help="候选框阈值，增强模式默认 0.10，快速模式 0.15")
    parser.add_argument("--fast", action="store_true", help="沿用上一版 640 单尺度跟踪，默认关闭行人过滤")
    parser.add_argument("--detail-size", type=int, help="默认 640 使用专项补检，960 用主模型放大补检，0 关闭")
    parser.add_argument("--device", help="例如 cpu 或 0，默认由 YOLO 选择")
    parser.add_argument("--batch", type=int, help="每批帧数，CUDA 默认 8，CPU 默认 1。显存不足时设 1")
    parser.add_argument("--fp16", action="store_true", help="可选 CUDA 半精度，可能改变临界检测结果")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--person-weights", type=Path, help="替换 COCO 人员模型")
    group.add_argument("--no-person", action="store_true", help="关闭人员过滤以做对照")
    parser.add_argument("--no-video", action="store_true", help="仅保存 CSV 和运行记录")
    args = parser.parse_args()
    if args.conf is None:
        args.conf = .15 if args.fast else .10
    if args.fast and args.detail_size:
        parser.error("--fast 不与高分辨率补检同时使用")
    if args.detail_size is None:
        args.detail_size = 0 if args.fast else (960 if args.weights else 640)
    if args.detail_size and (args.detail_size < 640 or args.detail_size % 32):
        parser.error("--detail-size 应为不小于 640 的 32 倍数，或 0")
    args.weights = args.weights or ROOT / "weights" / "best.pt"
    args.detail_weights = ROOT / "weights" / "slope_small.pt" if args.detail_size == 640 else None
    args.start_conf = max(args.conf, .35 if args.detail_weights else .25)
    if not args.fast and not args.no_person and args.person_weights is None:
        args.person_weights = ROOT / "weights" / "yolov8s.pt"
    if not 0 < args.conf <= 1:
        parser.error("--conf 应大于 0 且不超过 1")
    if args.batch is not None and args.batch < 1:
        parser.error("--batch 必须是正整数")
    try:
        run(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
