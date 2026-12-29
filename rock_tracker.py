"""单目落石候选融合、人员排除、ByteTrack 关联与短断轨接续。"""
import math
from statistics import median
from collections import deque
from types import SimpleNamespace

import numpy as np


def overlap(a, b):
    """交集面积与两个框各自面积。"""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w*h, (a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1])


def geometry(box):
    x1, y1, x2, y2 = box[:4]
    return (x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1


def duplicate(a, b):
    inter, aa, ab = overlap(a, b)
    if inter >= .48 * (aa + ab - inter):
        return True
    x, y, w, h = geometry(a)
    u, v, s, t = geometry(b)
    return (abs(x-u) < .34*min(w, s) and abs(y-v) < .34*min(h, t)
            and min(aa, ab) >= .25*max(aa, ab))


def on_person(box, person):
    """躯干和肢体优先排除。接近脚边且仅部分重叠的独立小框保留。"""
    x, y, _, h = geometry(box)
    a, b, c, d = person[:4]
    inter, area, person_area = overlap(box, person)
    height = d-b
    # 人体模型也会把近景岩块认成人。两框几乎重合且近方形时比较分数，
    # 不将这个例外用于人体内部的头部、鞋或其他局部框。
    if (len(person) >= 5 and inter >= .72*(area + person_area - inter)
            and .75 <= height/(c-a) <= 1.32 and box[4] >= .65 and box[4] > person[4]):
        return False
    # 与脚边只部分相交、中心已在人的侧缘且向下露出的紧凑框，可能是刚释放的石块。
    at_side = abs(x - (a+c)/2) >= .24*(c-a)
    if (height <= 2.0*(c-a) and at_side and box[3] > d+.12*h
            and .7*h <= box[2]-box[0] <= 1.4*h and inter < .73*area):
        return False
    if height >= 1.65*(c-a) and a-.06*height <= x <= c+.06*height:
        # 直立行人的脚部常超出人体框底边，小范围向下扩展。
        if b <= y <= d+.09*height:
            return True
    if inter <= 0:
        return False
    if inter >= .74*area:
        return True
    if not (a <= x <= c and b <= y <= d):
        return False
    return y < b + .69*height or box[3] < d+.08*h or inter >= .68*area


def fuse(base, detail, people, shape, stats):
    """补充小框后在原图坐标下去重。过滤在关联前完成，避免人员占用 ID。"""
    limit = min(shape[:2]) * .13
    candidates = [(r, False) for r in base]
    candidates.extend((r, True) for r in detail if max(r[2]-r[0], r[3]-r[1]) <= limit)
    kept = []
    for box, high_res in sorted(candidates, key=lambda z: -z[0][4]):
        if box[2]-box[0] < 2 or box[3]-box[1] < 2:
            stats["invalid_boxes"] += 1
        elif any(on_person(box, p) for p in people):
            stats["person_filtered"] += 1
        elif any(duplicate(box, other) for other in kept):
            stats["duplicates_removed"] += 1
        else:
            kept.append(box)
            if high_res:
                stats["detail_selected"] += 1
    return kept


class StableIDs:
    """在当前帧做双向唯一匹配。只接续实测框，缺失帧不写观测。"""

    def __init__(self, fps):
        self.max_gap = max(2, round(.70*fps))
        self.clear_gap = max(3, round(.25*fps))
        self.points = {}
        self.owners = {}
        self.next_id = 1
        self.resting = {}
        self.occluded = set()

    @staticmethod
    def cost(history, index, box):
        last, x, y, w, h = history[-1]
        gap = index - last
        u, v, s, t = geometry(box)
        if gap > 3 and len(history) >= 4:
            # 消失前的框常被挡掉一部分，用最近尺寸的中位数抵抗末帧收缩。
            w = max(w, median(p[3] for p in history))
            h = max(h, median(p[4] for p in history))
        ratio = max(w/s, s/w, h/t, t/h)
        if ratio > 1.85 or (gap > 3 and len(history) < 3):
            return math.inf
        # 估计本帧的匹配位置，不将估计点写入 CSV 或下一次拟合。
        # 用最近几个中心的拟合速度，减少滚动时框的形状和中心抖动带来的偏差。
        mean = sum(p[0] for p in history) / len(history)
        denom = sum((p[0]-mean)**2 for p in history)
        dx = sum((p[0]-mean)*(p[1]-x) for p in history) / denom if denom else 0
        dy = sum((p[0]-mean)*(p[2]-y) for p in history) / denom if denom else 0
        scale = math.sqrt(w*h)
        speed = math.hypot(dx, dy)
        distance = math.hypot(u-x, v-y)
        radius = scale * min(1.15, .47+.05*gap)
        if gap > 4:
            if speed < .012*scale or not distance:
                return math.inf
            cosine = (dx*(u-x)+dy*(v-y)) / (speed*distance)
            # 停下的目标旁边出现另一块石头时，微小抖动不足以解释大位移。
            if cosine < .65 or distance > 2.6*speed*gap:
                return math.inf
            # 方向稳定且有足够的位移证据时，容许滚动加速和近大远小。
            if cosine >= .92 and speed*gap >= .75*scale and len(history) >= 3:
                radius = max(radius, 1.3*math.sqrt(scale*math.sqrt(s*t)))
        error = math.hypot(u-x-dx*gap, v-y-dy*gap)
        if error > radius or distance > scale*(.55+.39*gap):
            return math.inf
        return error/radius + .35*math.log(ratio)

    def remember_rest(self, stable, history):
        if len(history) < 8:
            return
        last = list(history)[-8:]
        frame, x, y, w, h = last[-1]
        if frame-last[0][0] > 10:
            return
        prior = self.resting.get(stable)
        if prior and w*h > 1.4*prior[3]*prior[4]:
            return
        if all(math.hypot(px-x, py-y) <= .16*math.sqrt(w*h)
               and .7*w*h <= pw*ph <= 1.4*w*h
               for _, px, py, pw, ph in last):
            self.resting[stable] = (frame, x, y, w, h)

    def check_crossing(self, index, tracks, assigned):
        # 静止框和邻近运动框合成一个大框后，ByteTrack 可能把原号交给离开的目标。
        # 只有看到近邻消失、框明显变大、中心离开原位三项证据才拆开。
        self.resting = {k: p for k, p in self.resting.items()
                        if k in self.points and (index-p[0] <= self.max_gap or k in self.occluded)}
        self.occluded.intersection_update(self.points)
        missing = self.points.keys() - set(assigned.values())
        for raw, box in tracks:
            stable = assigned.get(raw)
            if stable not in self.resting:
                continue
            start, x, y, w, h = self.resting[stable]
            scale = math.sqrt(w*h)
            u, v, _, _ = geometry(box)
            if math.hypot(u-x, v-y) < .85*scale:
                continue
            if not any(p[3]*p[4] >= 1.7*w*h for p in self.points[stable]):
                continue
            if not any(len(self.points[k]) >= 3 and
                       math.hypot(self.points[k][-1][1]-x, self.points[k][-1][2]-y) < 1.5*scale
                       for k in missing):
                continue
            del assigned[raw]
            del self.owners[raw]
            self.occluded.add(stable)

    def match_cost(self, stable, index, box):
        if stable not in self.occluded:
            return self.cost(self.points[stable], index, box)
        _, x, y, w, h = self.resting[stable]
        u, v, s, t = geometry(box)
        if max(s/w, w/s, t/h, h/t) > 1.5:
            return math.inf
        return math.hypot(u-x, v-y) / (.24*math.sqrt(w*h))

    def assign(self, index, tracks, seeds=None):
        self.points = {k: h for k, h in self.points.items() if index-h[-1][0] <= self.max_gap}
        self.owners = {r: k for r, k in self.owners.items() if k in self.points}
        assigned = {}
        for raw, box in tracks:
            if raw in self.owners:
                assigned[raw] = self.owners[raw]
        self.check_crossing(index, tracks, assigned)
        free = self.points.keys() - set(assigned.values())
        edges = []
        for raw, box in tracks:
            if raw not in assigned:
                for stable in free:
                    cost = self.match_cost(stable, index, box)
                    if cost <= 1:
                        edges.append((cost, raw, stable))
        for cost, raw, stable in edges:
            if any(other <= cost+.18 and (r == raw or k == stable) and (r, k) != (raw, stable)
                   for other, r, k in edges):
                continue
            assigned[raw] = stable
            self.owners = {r: k for r, k in self.owners.items() if k != stable}
        result = []
        for raw, box in tracks:
            if raw not in assigned:
                assigned[raw] = self.next_id
                self.next_id += 1
            stable = assigned[raw]
            linked = stable in self.points and raw not in self.owners
            self.owners[raw] = stable
            history = self.points.setdefault(stable, deque(maxlen=10))
            # 上一帧已检出、本帧才获确认的真框仅用作初始运动证据。
            if not history and seeds and raw in seeds and seeds[raw][0] == index-1:
                history.append(seeds[raw])
            if history and index - history[-1][0] > self.clear_gap:
                history.clear()
            if stable in self.occluded:
                history.clear()
                self.occluded.remove(stable)
                del self.resting[stable]
            history.append((index, *geometry(box)))
            self.remember_rest(stable, history)
            result.append((stable, raw, box, linked))
        return result


class RockTracker:
    def __init__(self, fps, confidence, start_conf=.25):
        from ultralytics.trackers.byte_tracker import BYTETracker

        # 弱检测可维持已有轨迹，起始目标仍需较高分和 ByteTrack 帧间确认。
        self.tracker = BYTETracker(SimpleNamespace(
            track_high_thresh=max(.19, confidence), track_low_thresh=min(.08, confidence),
            new_track_thresh=max(start_conf, confidence), match_thresh=.80,
            track_buffer=max(2, round(.30*fps)), fuse_score=False))
        self.ids = StableIDs(fps)
        self.seeds = {}

    def update(self, index, candidates, shape):
        from ultralytics.engine.results import Boxes

        det = np.asarray([list(b[:5])+[0] for b in candidates], dtype=np.float32).reshape(-1, 6)
        tracked = self.tracker.update(Boxes(det, shape[:2]))
        output = []
        for row in tracked:
            # 使用本帧实际匹配的检测结果，避免未观测的估计位置混入测量。
            source = candidates[int(row[-1])]
            output.append((int(row[4]), source))
        result = self.ids.assign(index, output, self.seeds)
        self.seeds = {t.track_id: (index, *geometry(candidates[int(t.idx)]))
                      for t in self.tracker.tracked_stracks if not t.is_activated}
        return result
