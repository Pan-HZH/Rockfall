"""单目落石候选融合、人员排除、ByteTrack 关联与短断轨接续。"""
import math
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

    @staticmethod
    def cost(history, index, box):
        last, x, y, w, h = history[-1]
        gap = index - last
        u, v, s, t = geometry(box)
        ratio = max(w/s, s/w, h/t, t/h)
        if ratio > 1.85 or (gap > 3 and len(history) < 3):
            return math.inf
        # 估计本帧的匹配位置，不将估计点写入 CSV 或下一次拟合。
        first, x0, y0, *_ = history[0]
        duration = max(1, last-first)
        dx, dy = (x-x0)/duration, (y-y0)/duration
        scale = math.sqrt(w*h)
        if gap > 4 and (math.hypot(dx, dy) < .012*scale or dx*(u-x)+dy*(v-y) <= 0):
            return math.inf
        error = math.hypot(u-x-dx*gap, v-y-dy*gap)
        radius = scale * min(1.15, .47+.05*gap)
        if error > radius or math.hypot(u-x, v-y) > scale*(.55+.39*gap):
            return math.inf
        return error/radius + .35*math.log(ratio)

    def assign(self, index, tracks):
        self.points = {k: h for k, h in self.points.items() if index-h[-1][0] <= self.max_gap}
        self.owners = {r: k for r, k in self.owners.items() if k in self.points}
        assigned = {}
        for raw, box in tracks:
            if raw in self.owners:
                assigned[raw] = self.owners[raw]
        free = self.points.keys() - set(assigned.values())
        edges = []
        for raw, box in tracks:
            if raw not in assigned:
                for stable in free:
                    cost = self.cost(self.points[stable], index, box)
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
            history = self.points.setdefault(stable, deque(maxlen=6))
            if history and index - history[-1][0] > self.clear_gap:
                history.clear()
            history.append((index, *geometry(box)))
            result.append((stable, raw, box, linked))
        return result


class RockTracker:
    def __init__(self, fps, confidence):
        from ultralytics.trackers.byte_tracker import BYTETracker

        # 弱检测可维持已有轨迹，起始目标仍需较高分和 ByteTrack 帧间确认。
        self.tracker = BYTETracker(SimpleNamespace(
            track_high_thresh=max(.19, confidence), track_low_thresh=min(.08, confidence),
            new_track_thresh=max(.25, confidence), match_thresh=.80,
            track_buffer=max(2, round(.30*fps)), fuse_score=False))
        self.ids = StableIDs(fps)

    def update(self, index, candidates, shape):
        from ultralytics.engine.results import Boxes

        det = np.asarray([list(b[:5])+[0] for b in candidates], dtype=np.float32).reshape(-1, 6)
        tracked = self.tracker.update(Boxes(det, shape[:2]))
        output = []
        for row in tracked:
            # 使用本帧实际匹配的检测结果，避免未观测的估计位置混入测量。
            source = candidates[int(row[-1])]
            output.append((int(row[4]), source))
        return self.ids.assign(index, output)
