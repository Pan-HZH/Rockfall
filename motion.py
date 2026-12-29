"""单目观测的计时、短窗速度与分段统计。所有空间量均为图像像素。"""
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np


class FrameClock:
    """按显示时间戳计时。时间戳缺失、重复或倒退时退回名义帧间隔。"""

    def __init__(self, fps):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("视频帧率无效，无法计算像素速度。")
        self.step = 1 / fps
        self.last = None
        self.fallbacks = 0

    def advance(self, msec):
        t = msec / 1000
        if not math.isfinite(t) or t < 0 or (self.last is not None and t <= self.last):
            t = 0.0 if self.last is None else self.last + self.step
            self.fallbacks += 1
        self.last = t
        return t


def speed_px_s(history):
    """对最近 5～8 个观测按实际时间做最小二乘拟合。缺测时返回空值。"""
    if len(history) < 5:
        return ""
    points = np.asarray(list(history)[-8:], dtype=float)
    t = points[:, 0] - points[:, 0].mean()
    denom = t @ t
    if denom < 1e-12:
        return ""
    vx, vy = (t @ points[:, 1:]) / denom
    return round(math.hypot(vx, vy), 2)


SEGMENT_FIELDS = ("track_id", "first_frame", "last_frame", "observations", "missed_frames",
                  "duration_s", "mean_conf", "max_offset_px", "peak_speed_px_s")


@dataclass
class Segment:
    """一个 ID 的连续观测。绘图只留一秒，速度估计独立保留最近 8 个点。"""
    track_id: int
    first_frame: int
    origin: tuple
    fit: deque = field(default_factory=lambda: deque(maxlen=8))
    trail: deque = field(default_factory=deque)
    count: int = 0
    confidence: float = 0.0
    max_offset: float = 0.0
    peak_speed: float | None = None
    last_frame: int = -1

    def add(self, frame, t, cx, cy, conf):
        if frame <= self.last_frame:
            raise ValueError(f"同一目标的帧号未递增，ID={self.track_id}，帧={frame}")
        self.last_frame = frame
        self.count += 1
        self.confidence += conf
        _, x0, y0 = self.origin
        self.max_offset = max(self.max_offset, math.hypot(cx - x0, cy - y0))
        self.fit.append((t, cx, cy))
        self.trail.append((t, cx, cy))
        while t - self.trail[0][0] > 1.0:
            self.trail.popleft()
        speed = speed_px_s(self.fit)
        if speed != "":
            self.peak_speed = max(self.peak_speed or 0, speed)
        return speed

    def summary(self):
        return (self.track_id, self.first_frame, self.last_frame, self.count,
                self.last_frame - self.first_frame + 1 - self.count,
                round(self.fit[-1][0] - self.origin[0], 6), round(self.confidence / self.count, 4),
                round(self.max_offset, 2), self.peak_speed)


class TrackHistory:
    """只在内存中保存活跃段。长间断后即使 ID 相同也重新计算速度。"""

    def __init__(self, fps, write_summary):
        self.gap = max(0.25, 3 / fps)
        self.active = {}
        self.write_summary = write_summary

    def expire(self, t=math.inf):
        for tid, segment in list(self.active.items()):
            if t - segment.fit[-1][0] > self.gap:
                self.write_summary(segment.summary())
                del self.active[tid]

    def record(self, tid, frame, t, cx, cy, conf):
        if tid not in self.active:
            self.active[tid] = Segment(tid, frame, (t, cx, cy))
        segment = self.active[tid]
        speed = segment.add(frame, t, cx, cy, conf)
        return speed, segment.trail
