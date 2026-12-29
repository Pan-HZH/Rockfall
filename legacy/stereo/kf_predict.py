# -*- coding: utf-8 -*-
"""卡尔曼滤波核心：常加速度状态估计 + 物理约束 + 分级外推（供预测器调用）。

本模块只提供状态估计，不含评估/落盘逻辑；被 predict_with_slope.py 作为库 import。对外接口:
  load_tracks(csv_path)  读 stereo_track_rock.csv -> {tid: [(frame, time, x, y, z), ...]}
  kf_filter(points)      逐点滤波 -> [(frame, time, 状态9维, 协方差9x9), ...]
  extrapolate(x, P, k)   由状态外推 k 帧 -> (位置3D, 位置协方差3x3)

状态向量 [X,Y,Z,Vx,Vy,Vz,Ax,Ay,Az] (mm, mm/s, mm/s²)，测量 [X,Y,Z]。
鲁棒更新: innovation 马氏距离 > GATE_SIGMA 时按比例降权。
物理约束: Vz<=0(只朝相机滚)、|V|<=VMAX_MMS(25m/s)。
3D 坐标为左相机系，单位 mm。
"""
import csv

import numpy as np

# ---------------- 可调参数 ----------------
FPS = 30.0                 # 视频帧率(与 time_s 列核对)
K_STEPS = (15, 30, 60)     # 提前量(帧): 0.5s / 1s / 2s
MIN_HIST = 8               # 外推所需最小历史帧数(约 0.27s 预热)
GATE_SIGMA = 4.0           # 鲁棒更新门限: innovation 马氏距离超过则降权
VMAX_MMS = 25000.0         # 速度上限 25 m/s(压掉 SGBM 假尖峰)

# KF 噪声参数(单位 mm, mm/s, mm/s^2)
P0_POS = (300.0) ** 2      # 初始位置协方差
P0_VEL = (1500.0) ** 2     # 初始速度协方差
P0_ACC = (3000.0) ** 2     # 初始加速度协方差
Q_ACC = (800.0) ** 2       # 过程噪声: 加速度随机游走强度(mm/s^2)^2
R_XY = (100.0) ** 2        # 测量噪声: x/y(像素定位误差较小)
R_Z = (450.0) ** 2         # 测量噪声: z(SGBM 远区抖动大)

R_MEAS = np.diag([R_XY, R_XY, R_Z])   # 测量噪声矩阵 R

Q_EXTRAP_SCALE = 250.0  # 外推过程噪声放大倍数: 补偿"常加速模型 vs 真实滚动"的模型误差
                        # (参数扫描确定: k15 命中率 91.1%, 落于 85~95% 目标区间)


def load_tracks(csv_path):
    """读 CSV -> {tid: [(frame, time, x, y, z), ...]} 按帧排序; 毫米单位。"""
    tracks = {}
    with open(csv_path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            tid = int(r["track_id"])
            if tid == -1:
                continue
            try:
                x, y, z = float(r["x_mm"]), float(r["y_mm"]), float(r["z_mm"])
            except (TypeError, ValueError):
                continue
            if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(z)):
                continue
            tracks.setdefault(tid, []).append(
                (int(r["frame"]), float(r["time_s"]), x, y, z))
    for tid in tracks:
        tracks[tid].sort()
    return tracks


def make_F(dt):
    """常加速度状态转移矩阵 (9x9)。"""
    F = np.eye(9)
    for i in range(3):
        F[i, 3 + i] = dt
        F[i, 6 + i] = 0.5 * dt * dt
        F[3 + i, 6 + i] = dt
    return F


def make_Q(dt, q=None):
    """离散白噪声加速模型过程噪声 (9x9)。"""
    if q is None:
        q = Q_ACC
    G = np.zeros((9, 3))
    for i in range(3):
        G[i, i] = 0.5 * dt * dt
        G[3 + i, i] = dt
        G[6 + i, i] = 1.0
    return q * dt * (G @ G.T)


def enforce_constraints(x):
    """物理约束投影: z 单调减(朝相机), 速度上限。原地修改状态向量。"""
    x[5] = min(x[5], 0.0)                 # Vz <= 0
    v = x[3:6]
    vmag = np.linalg.norm(v)
    if vmag > VMAX_MMS:
        x[3:6] = v * (VMAX_MMS / vmag)
    return x


def kf_filter(points):
    """对单目标的 (frame,time,x,y,z) 序列做 KF 平滑, 返回逐点后验状态列表。

    处理帧间断: 按实际帧间隔执行多次预测步(无测量时仅预测)。
    鲁棒更新: innovation 马氏距离 > GATE_SIGMA 时该测量降权(乘以 1/d)。
    """
    n = len(points)
    F0 = make_F(1.0 / FPS)
    H = np.zeros((3, 9)); H[:3, :3] = np.eye(3)
    R = R_MEAS.copy()
    P = np.zeros((9, 9))
    P[:3, :3] = P0_POS * np.eye(3)
    P[3:6, 3:6] = P0_VEL * np.eye(3)
    P[6:, 6:] = P0_ACC * np.eye(3)

    states = []
    first = True
    for i, (fr, ts, xm, ym, zm) in enumerate(points):
        if first:
            x = np.zeros(9)
            x[:3] = [xm, ym, zm]
            first = False
        else:
            prev_fr = points[i - 1][0]
            n_gap = max(1, fr - prev_fr)
            dt = n_gap / FPS
            F = make_F(dt)
            Q = make_Q(dt)
            x = F @ x
            P = F @ P @ F.T + Q
        # 测量更新(鲁棒)
        z = np.array([xm, ym, zm])
        innov = z - H @ x
        S = H @ P @ H.T + R
        d2 = float(innov.T @ np.linalg.solve(S, innov))
        w = 1.0
        if d2 > GATE_SIGMA * GATE_SIGMA:
            w = GATE_SIGMA / np.sqrt(d2)      # 超门限降权(不丢弃, 平滑过渡)
        K = P @ H.T @ np.linalg.solve(H @ P @ H.T + R / w, np.eye(3))
        x = x + K @ innov
        P = (np.eye(9) - K @ H) @ P
        x = enforce_constraints(x)
        states.append((fr, ts, x.copy(), P.copy()))
    return states


def extrapolate(x, P, k):
    """从状态 x 外推 k 帧, 返回 (位置3D, 位置协方差3x3)。迭代式传播。
    外推 Q 放大 Q_EXTRAP_SCALE 倍以覆盖模型误差(协方差膨胀)。"""
    F = make_F(1.0 / FPS)
    Q = make_Q(1.0 / FPS) * Q_EXTRAP_SCALE
    xk, Pk = x.copy(), P.copy()
    for _ in range(k):
        xk = F @ xk
        Pk = F @ Pk @ F.T + Q
    pos = xk[:3]
    var = Pk[:3, :3]
    return pos, var
