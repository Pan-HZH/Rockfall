# -*- coding: utf-8 -*-
"""预测锥视频渲染: 在已标注视频上叠加 KF 预测轨迹与 3σ 预测锥。

输入:
  - tracking_output/video_174256/stereo_track_rock_labeled.mp4 (已有检测框+轨迹)
  - tracking_output/video_174256/prediction_frames.csv (k15/30/60 外推 3D 点 + k15 锥主轴)
  - calib_params.json (P1 投影 + remap 表)
输出:
  - tracking_output/video_174256/stereo_track_rock_pred.mp4

投影链: 3D(左相机系,mm) -> P1 -> 校正图像素 -> remap 查表 -> 原始图像素
"""
from pathlib import Path
from os import environ

LEGACY_DIR = Path(environ.get("ROCKFALL_LEGACY", Path(__file__).resolve().parent / "local"))

import csv
import os

import cv2
import numpy as np

from calib_loader import load_calibration

BASE = str(LEGACY_DIR)
CALIB = str(Path(__file__).with_name('calib_params.json'))
DEFAULT_NAME = "174256"
# 以下路径由 --name 推导: tracking_output/video_<name>/...

# 合并映射: 预测端把同一石头的分裂 track 合并(如 174256 track4+5),
# prediction_frames.csv 统一用主 track_id=4, 但检测框 CSV 里后半段仍是
# track_id=5 -> 渲染时把 track5 的框中心映射到 track4, 预测线才能画出来
CENTER_MERGE = {}   # (视频名, 副track) -> 主track; CSV 已由 remap_track_ids.py 重映射, 无需渲染层合并

FPS = 30.0
K2T = {15: "0.5s", 30: "1s", 60: "2s"}
# 预测线: 用与历史轨迹"实线"明显区分的"虚线", 统一亮黄色
# 历史轨迹是实线 + track 调色板(黄/品红/青/橙/紫/红/绿/蓝), 避免撞色
PRED_COLOR = (0, 255, 255)          # 黄色(BGR) - 与 track 1 调色板同色, 改用虚线区分
DOT_RADIUS = 5                      # 预测点半径
TEXT_SCALE = 0.5
DASH_GAP = 14                       # 虚线段长度(像素)
# 注: 早期版本有 force-extend(MIN_PRED_LEN_PX=50) 把过短的预测点拉长, 但它在
# 撞墙帧(k60 钳到 MIN_Z)会让 e60 沿 direction 延伸 240px, 与真实投影的 e15/e30
# 不共线, 加剧"撞墙反弹"视觉。现在删除 force-extend: 端点一律用真实 3D 投影,
# line_ok=False(投影无效/撞墙)的段不画, 预测线自然截止在最后一个有效点。


def build_projector():
    calib = load_calibration(CALIB)
    size = calib["image_size"]
    K1, D1 = calib["left_camera_matrix"], calib["left_distortion"]
    K2, D2 = calib["right_camera_matrix"], calib["right_distortion"]
    R, T = calib["R"], calib["T"]
    R1, _, P1, _, _, _, _ = cv2.stereoRectify(K1, D1, K2, D2, size, R, T)
    map1, map2 = cv2.initUndistortRectifyMap(K1, D1, R1, P1, size, cv2.CV_16SC2)
    # 注意: 本环境 CV_16SC2 的 map1 值已是像素坐标(非定点×16), 不能除 16!
    # 实测: map1[240,320]=(325,247) 与 CV_32FC2 map32[240,320]=(325.4,247.6) 一致
    # 之前误除 16 把整幅映射缩到 1/16 -> 所有 3D 预测点投影到左上角
    map1f = map1.astype(np.float32)
    return P1, map1f


def project3d(p3d, P1, map1f):
    """3D 点(N,3, mm) -> 原始图像素(N,2)。返回可能含 NaN(投影越界)。"""
    n = p3d.shape[0]
    ph = P1 @ np.vstack([p3d.T, np.ones(n)])          # (3,N)
    z = ph[2]
    ok = (z > 1.0) & np.isfinite(ph).all(axis=0)
    u = np.full(n, np.nan); v = np.full(n, np.nan)
    if not ok.any():
        return np.column_stack([u, v])
    uu = ph[0, ok] / z[ok]
    vv = ph[1, ok] / z[ok]
    h, w = map1f.shape[:2]
    x = np.clip(uu, 0, w - 1.001); y = np.clip(vv, 0, h - 1.001)
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
    x1 = np.minimum(x0 + 1, w - 1); y1 = np.minimum(y0 + 1, h - 1)
    wx = (x - x0)[:, None]; wy = (y - y0)[:, None]
    raw = (map1f[y0, x0] * (1 - wx) * (1 - wy) + map1f[y0, x1] * wx * (1 - wy)
           + map1f[y1, x0] * (1 - wx) * wy + map1f[y1, x1] * wx * wy)
    out = np.full((n, 2), np.nan)
    out[ok] = raw
    return out


def load_pred_frames(path):
    """prediction_frames.csv -> {(frame,tid): {k15:(x,y,z), k30:..., k60:...,
    cur:(x,y,z) 预测起点(平滑3D中心)}}"""
    data = {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            fr, tid = int(r["frame"]), int(r["track_id"])
            item = {}
            for k in (15, 30, 60):
                item[f"k{k}"] = np.array([float(r[f"k{k}_x"]), float(r[f"k{k}_y"]),
                                          float(r[f"k{k}_z"])])
            # 预测起点(平滑 3D 中心, 与预测点同源): 渲染画线用它投影当起点,
            # 避免检测框中心/原始测量与预测轨迹错位导致"起点拐弯"
            item["cur"] = np.array([float(r["cur_x"]), float(r["cur_y"]), float(r["cur_z"])])
            data[(fr, tid)] = item
    return data


def load_centers(path):
    """stereo_track_rock.csv -> {(frame,tid): (cx,cy, x3d,y3d,z3d)} 检测框中心 + 当前 3D 测距"""
    c = {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            tid = int(r["track_id"])
            if tid == -1:
                continue
            # 合并映射: 副 track 的框归到主 track (同一石头, 预测统一标号)
            main_tid = CENTER_MERGE.get((VIDEO_NAME, tid), tid)
            c[(int(r["frame"]), main_tid)] = (
                (int(r["x1"]) + int(r["x2"])) // 2,
                (int(r["y1"]) + int(r["y2"])) // 2,
                float(r["x_mm"]), float(r["y_mm"]), float(r["z_mm"]),
            )
    return c


def draw_dashed_line(img, a, b, color, thickness=4, dash=14):
    """在 a-b 之间画虚线(用于预测线, 与历史实线区分)。"""
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    d = b - a
    dist = np.linalg.norm(d)
    if dist < 1.0:
        return
    n = max(1, int(dist / dash))
    unit = d / dist * dash
    for i in range(0, n, 2):
        s = a + i * unit
        e = a + min(i + 1, n) * unit
        cv2.line(img, tuple(np.round(s).astype(int)), tuple(np.round(e).astype(int)),
                 color, thickness, cv2.LINE_AA)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="预测轨迹视频渲染")
    ap.add_argument("--name", default=DEFAULT_NAME,
                    help="视频名: 读 tracking_output/video_<name> 下数据")
    args = ap.parse_args()
    d = os.path.join(BASE, f"tracking_output\\video_{args.name}")
    globals()["VIDEO_NAME"] = args.name
    VIDEO_IN = os.path.join(d, "stereo_track_rock_labeled.mp4")
    VIDEO_OUT = os.path.join(d, "stereo_track_rock_pred.mp4")
    PRED_CSV = os.path.join(d, "prediction_frames.csv")
    TRACK_CSV = os.path.join(d, "stereo_track_rock.csv")
    print(f"渲染 {args.name}: {VIDEO_IN} -> {VIDEO_OUT}")

    P1, map1f = build_projector()
    pred = load_pred_frames(PRED_CSV)
    centers = load_centers(TRACK_CSV)

    cap = cv2.VideoCapture(VIDEO_IN)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(VIDEO_OUT, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))

    def draw_legend(img, active):
        """与历史轨迹同款风格的小图例: 黄线=预测。"""
        if active:
            txt = "PRED"
            x = w - 150
            cv2.line(img, (x, 24), (x + 46, 24), PRED_COLOR, 3)
            cv2.putText(img, txt, (x + 54, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, PRED_COLOR, 2)
            for i, k in enumerate((15, 30, 60)):
                y0 = 52 + i * 24
                cv2.circle(img, (x + 6, y0), DOT_RADIUS, PRED_COLOR, -1)
                cv2.putText(img, K2T[k], (x + 18, y0 + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, PRED_COLOR, 2)

    for i in range(total):
        ok, img = cap.read()
        if not ok:
            break
        has_pred = False

        for (fr, tid), item in pred.items():
            if fr != i:
                continue
            ctr_info = centers.get((i, tid))
            if ctr_info is None:
                continue
            has_pred = True
            cx, cy, x3d, y3d, z3d = ctr_info

            # 投影当前帧 3D 中心 + k15/30/60 三个预测点
            # 起点用 CSV 真实 3D 测距(不再用错误的 2D 像素 (cx,cy,0) —— 除零永远 NaN)
            cur_3d = np.array([x3d, y3d, z3d])
            p3d_pred = np.vstack([item["k15"], item["k30"], item["k60"]])  # (3,3)
            p3d_all = np.vstack([cur_3d[None, :], p3d_pred])              # (4,3)
            px_all = project3d(p3d_all, P1, map1f)
            px_cur = px_all[0]                # 当前 3D 中心像素
            px = px_all[1:]                   # (3,2) k15/k30/k60 像素
            # 预测起点像素: 用预测数据自带的平滑 3D 中心(与 k15/30/60 同源),
            # 保证画线起点与预测轨迹严格衔接(检测框中心/原始测量可能偏移
            # 10+px, 导致起点->k15 连线与预测方向大角度偏差, 视觉"拐弯")
            p0_3d = item["cur"] if "cur" in item else cur_3d
            p0_px = project3d(p0_3d[None, :], P1, map1f)[0]
            # 撞墙检测: k60 的 z 逼近镜头时, 透视非线性会让 k30->k60 投影剧烈回折
            # (用户看到的"撞右边缘反弹"). k60 z < 1500mm(1.5m 内)即视为撞墙:
            # k30->k60 段不渲染, 预测线在 k30 自然截止. (被 MIN_Z=700 钳的帧
            # z=700 必触发; 自然外推逼近镜头的帧也提前截断, 避免 2s 预测点
            # 画到画面边缘外的回折区)
            k60_wall_hit = float(item["k60"][2]) <= 1500.0
            line_ok = np.array([
                (np.isfinite(px[i]).all()) and not (i == 2 and k60_wall_hit)
                for i in (0, 1, 2)
            ])  # i=0,1,2 对应 k15,k30,k60; k60 撞墙则 line_ok[2]=False
            # 最小位移: 起点到 k15 像素位移 < 5px 时预测无意义(石头贴镜头, 各预测点
            # 几乎重合, 方向被噪声主导, 画出来是乱点/折角) -> 整帧不画预测
            if np.isfinite(px[0]).all() and np.linalg.norm(px[0] - p0_px) < 5.0:
                continue

            # 计算预测方向: 用最远有效预测点, 与预测起点 p0_px 的 2D 像素位移。
            # (p0_px 是平滑 3D 中心投影, 噪声小; 原始测量 px_cur 的 z 抖动可能 NaN)
            direction = None
            for idx in (2, 1, 0):           # 优先 k60, 再 k30, 再 k15
                if line_ok[idx] and np.isfinite(p0_px).all():
                    dx = float(px[idx, 0] - p0_px[0])
                    dy = float(px[idx, 1] - p0_px[1])
                    norm = (dx * dx + dy * dy) ** 0.5
                    if norm > 1.0:
                        direction = np.array([dx / norm, dy / norm])
                        break
            if direction is None and np.isfinite(p0_px).all():
                # 兜底: 用当前帧历史速度(stereo_track 已算)的方向
                pass
            if direction is None:
                continue

            # 三级预测端点: 一律用真实 3D 投影(无 force-extend)。
            # line_ok=False 的点(投影无效/撞墙)返回 None, 由画线循环跳过。
            def endpoint_at(k_idx):
                if line_ok[k_idx]:
                    return tuple(int(v) for v in px[k_idx])
                return None

            e15 = endpoint_at(0)
            e30 = endpoint_at(1)
            e60 = endpoint_at(2)
            epts = [e15, e30, e60]

            # 预测线: 虚线 + 渐变粗细(2s 端最粗), 只画 line_ok 的段。
            # 起点用预测起点投影 p0_px(与预测点同源), 撞墙段(k30->k60 透视回折)
            # 不画 —— 预测线在最后一个有效点自然截止。
            for j in range(1, 4):
                if not line_ok[j - 1]:
                    continue
                a = (int(p0_px[0]), int(p0_px[1])) if j == 1 else epts[j - 2]
                b = epts[j - 1]
                if a is None or b is None:
                    continue
                thickness = 2 + j                # 3/4/5
                draw_dashed_line(img, a, b, PRED_COLOR, thickness=thickness, dash=DASH_GAP)

            # 末端箭头: 指向最后一个有效预测点(不指向撞墙点), 起点同 p0_px
            for j in range(3, 0, -1):
                if line_ok[j - 1] and epts[j - 1] is not None:
                    cv2.arrowedLine(img, (int(p0_px[0]), int(p0_px[1])), epts[j - 1], PRED_COLOR,
                                    4, tipLength=0.12)
                    break

            # 三个预测点: 只在 line_ok 且画面内画圆+标签; 画面外的不画(避免堆边)
            for ep, k, ok in zip(epts, (15, 30, 60), line_ok):
                if not ok or ep is None:
                    continue
                if not (0 <= ep[0] < w and 0 <= ep[1] < h):
                    continue
                cv2.circle(img, ep, DOT_RADIUS + 2, (0, 0, 0), -1)
                cv2.circle(img, ep, DOT_RADIUS, PRED_COLOR, -1)
                tx, ty = ep[0] + 8, max(20, ep[1] - 8)
                cv2.putText(img, K2T[k], (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                            TEXT_SCALE, (0, 0, 0), 3)
                cv2.putText(img, K2T[k], (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                            TEXT_SCALE, PRED_COLOR, 1)

            # 检测框中心画一个醒目的黄色大星标(让"起点"也跳出来)
            cv2.drawMarker(img, (int(cx), int(cy)), PRED_COLOR,
                           cv2.MARKER_STAR, 22, 3)

        draw_legend(img, has_pred)
        writer.write(img)
        if i % 100 == 0:
            print(f"帧 {i}/{total}")
    cap.release()
    writer.release()
    print(f"完成: {VIDEO_OUT}")


if __name__ == "__main__":
    main()
