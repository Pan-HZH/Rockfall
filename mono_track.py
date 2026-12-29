"""单路视频落石检测与二维跟踪。只记录已观测到的目标，不外推未来轨迹。"""
import argparse
import csv
import math
import os
from collections import deque
from datetime import datetime
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
FIELDS = ("frame", "time_s", "track_id", "x1", "y1", "x2", "y2", "conf",
          "cx_px", "cy_px", "speed_px_s")


def speed_px_s(history):
    """按最近 5～8 次观测的实际时间拟合图像速度，跨较长缺测不计算。"""
    if len(history) < 5:
        return ""
    points = np.asarray(list(history)[-8:], dtype=float)
    t = points[:, 0] - points[:, 0].mean()
    if t @ t < 1e-12:
        return ""
    vx, vy = (t @ points[:, 1:]) / (t @ t)
    return round(math.hypot(vx, vy), 2)


def observations(model, frame, people, conf, device):
    """每帧调用一次，ByteTrack 在同一视频中保持 ID。"""
    boxes = model.track(frame, persist=True, tracker="bytetrack.yaml", imgsz=640,
                        conf=conf, classes=[0], device=device, verbose=False)[0].boxes
    if boxes is None or boxes.id is None:
        return
    persons = []
    if people is not None:
        result = people.predict(frame, imgsz=640, conf=0.25, classes=[0],
                                device=device, verbose=False)[0]
        persons = result.boxes.xyxy.cpu().tolist()
    boxes = boxes.cpu()
    for tid, rect, score in zip(boxes.id.tolist(), boxes.xyxy.tolist(), boxes.conf.tolist()):
        x1, y1, x2, y2 = map(round, rect)
        if x2 <= x1 or y2 <= y1:
            continue
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if any(a <= cx <= c and b <= cy <= d for a, b, c, d in persons):
            continue
        yield int(tid), (x1, y1, x2, y2), round(score, 4), cx, cy


def draw(frame, row, history):
    tid = row["track_id"]
    color = ((57, 228, 255), (255, 186, 55), (108, 229, 114), (212, 114, 255))[tid % 4]
    line = np.asarray([(round(x), round(y)) for _, x, y in history], dtype=np.int32)
    if len(line) >= 2:
        cv2.polylines(frame, [line], False, color, 2, cv2.LINE_AA)
    x1, y1, x2, y2 = (row[key] for key in ("x1", "y1", "x2", "y2"))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    text = f"#{tid}  {row['conf']:.2f}"
    if row["speed_px_s"] != "":
        text += f"  {row['speed_px_s']:.0f} px/s"
    anchor = (max(0, min(x1, frame.shape[1] - 196)), max(17, y1 - 5))
    for pen, width in [((20, 20, 20), 3), (color, 1)]:
        cv2.putText(frame, text, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.53, pen, width, cv2.LINE_AA)


def run(args):
    for path in (args.video, args.weights, args.person_weights):
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"找不到文件：{path}")
    try:
        import lap  # ByteTrack 的关联求解依赖
    except ImportError as exc:
        raise RuntimeError("当前解释器缺少 lap，请切换到 yolov8 环境或安装 requirements.txt。") from exc
    from ultralytics import YOLO
    model = YOLO(str(args.weights))
    people = YOLO(str(args.person_weights)) if args.person_weights else None
    if people is not None and people.names[0] != "person":
        raise ValueError("行人模型的类别 0 应为 person。")
    cap = cv2.VideoCapture(str(args.video))
    writer = None
    histories = {}
    count, frame_idx, last_t = 0, 0, -1.0
    try:
        ok, frame = cap.read()
        if not ok:
            raise ValueError("无法读取视频首帧，请检查路径和编码。")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("无法读取有效帧率，请检查视频。")
        size = frame.shape[1], frame.shape[0]
        folder = args.out / (args.video.stem + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        folder.mkdir(parents=True, exist_ok=False)
        if not args.no_video:
            writer = cv2.VideoWriter(str(folder / "tracked.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            if not writer.isOpened():
                raise RuntimeError("无法创建 MP4，可用 --no-video 只导出 CSV。")
        print(f"输入 {size[0]}×{size[1]}，{fps:.3f} fps。输出至 {folder}", flush=True)
        with (folder / "tracks.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            table = csv.DictWriter(handle, fieldnames=FIELDS)
            table.writeheader()
            while ok:
                t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if not math.isfinite(t) or t < 0 or t <= last_t:
                    t = 0.0 if frame_idx == 0 else last_t + 1 / fps
                last_t = t
                for tid in list(histories):
                    if t - histories[tid][-1][0] > max(0.25, 3 / fps):
                        del histories[tid]
                for tid, rect, score, cx, cy in observations(model, frame, people, args.conf, args.device):
                    history = histories.setdefault(tid, deque(maxlen=max(8, math.ceil(fps) + 1)))
                    history.append((t, cx, cy))
                    while len(history) > 1 and t - history[0][0] > 1.0:
                        history.popleft()
                    row = dict(zip(FIELDS, (frame_idx, round(t, 6), tid, *rect, score,
                                            cx, cy, speed_px_s(history))))
                    table.writerow(row)
                    count += 1
                    if writer is not None:
                        draw(frame, row, history)
                if writer is not None:
                    writer.write(frame)
                frame_idx += 1
                ok, frame = cap.read()
        print(f"已读取 {frame_idx} 帧，记录 {count} 个目标框。")
        return folder
    finally:
        cap.release()
        if writer is not None:
            writer.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="单个未标注的视频文件")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights" / "best.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "runs", help="输出根目录")
    parser.add_argument("--conf", type=float, default=0.15, help="落石检测置信度")
    parser.add_argument("--device", help="例如 cpu 或 0，默认由 YOLO 选择")
    parser.add_argument("--person-weights", type=Path, help="可选 COCO 行人权重，默认不启用")
    parser.add_argument("--no-video", action="store_true", help="仅写 CSV")
    args = parser.parse_args()
    if not 0 < args.conf <= 1:
        parser.error("--conf 应大于 0 且不超过 1")
    run(args)


if __name__ == "__main__":
    main()
