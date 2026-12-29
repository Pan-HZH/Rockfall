# -*- coding: utf-8 -*-
"""轨迹预测主脚本: KF 常加速度外推 + 累计方向门控。

策略(数据驱动的方向修正):
  1. 基础: KF 常加速度外推给出预测位置(含位移长度 L 和方向 d_kf)
  2. 方向修正: 落石轨迹的逐帧位移方向被 SGBM 测距噪声严重污染
     (相邻帧方向夹角中位数可达 156°), KF 短时外推方向常偏离真实运动
     60~80°; 而整段轨迹的累计位移方向(首尾相减)噪声平均后非常稳定
     (真实直线轨迹上偏差仅 ~14°)
  3. 门控: 当累计方向与 KF 方向夹角 > 45° 且累计位移 > 300mm 时,
     预测方向改用累计方向(稳定趋势), 否则保留 KF 方向(敏捷)
  4. 长度: 始终用 KF 外推长度(保留速度/加速度信息)

结论(174820 大样本 339/294/204 + 174256 双视频验证):
  - 174820: k15 1.32->1.24m, k30 3.09->2.78m, k60 10.76->10.21m (全改善)
  - 174256: 持平 (门控保护弧线轨迹下的 KF)
  - 不再依赖坡面高度场(累计方向本身就能兜底 KF 发散), 换场景无需建模

输出:
  - prediction_frames.csv (渲染直接用)
  - prediction_eval.json (回测指标)
"""
from pathlib import Path
from os import environ

LEGACY_DIR = Path(environ.get("ROCKFALL_LEGACY", Path(__file__).resolve().parent / "local"))

import argparse
import csv
import json
import os

import numpy as np

import kf_predict as kp

BASE = str(LEGACY_DIR)
DEFAULT_NAME = "174256"

# 方向参数
MIN_CUM_DISP_MM = 300.0   # 累计位移小于此值 -> 数据不足, 用 KF
CUM_WINDOW = 40           # 累计方向滑动窗口(帧): 40 ≈ 1.3s
                          # 整段(9999)在段末端方向滞后(近处透视/加速), 右边缘方向
                          # 夹角 151°; 窗口 40 滤噪且跟随局部, 右边缘夹角降到 43°

# 静止检测: 石头滚完停在原地(如 174820 track2 石头B 帧334 后 z 恒定 1763),
# 不应再画预测轨迹
STOP_WINDOW = 20          # 静止判据窗口(帧)
STOP_DISP_MM = 200.0      # 近 STOP_WINDOW 帧位移 < 此值 -> 判定静止
STOP_WINDOW_FAST = 5      # 快速静止判据窗口(帧): 石头减速停下时(如 174820 track3
                          # f316-333, 实际dx从+27降到-14) 预测线还按历史方向延伸,
                          # 像素夹角 147-180°(用户投诉"平行右边缘"的来源之一)。
                          # 近 5 帧位移 < 此值即停, 提前截断减速段
STOP_DISP_FAST_MM = 50.0

LEN_NEAR_WINDOW = 10      # 预测长度用"近 N 帧速度"(mm/s), 与段平均速度取 min:
                          # 石头减速时长度自动收缩, 预测线贴近实际位移
                          # (174820 track3 f316+ 减速段, 段平均 0.26m 仍画满,
                          #  近帧速度让长度缩到 0.1m 以下)

MIN_Z_MM = 700.0          # 预测点最小深度: 落石不会穿过相机平面(z<0),
                          # 预测长度按剩余深度截断, 防止预测点穿地(174256 石头4
                          # 滚到 z≈1075 时平均速度外推 0.5s 就到 z=-800, 投影全 NaN)
                          # 注意: 300 仍太贴镜头——透视投影 u=f·x/z, z 逼近 0 时
                          # 投影爆炸(z=300 处 2s 预测点投影剧烈回折, 用户看到的
                          # "撞墙反弹"折线), 提到 700 后预测线最远到镜头前 0.7m

# 轨迹分割参数(ID 复用修正)
# ByteTrack/合并逻辑会把先后滚过的多块石头合并成一个长轨迹(方向一致+时间紧挨),
# 预测时需按物理突变切成真段。
# 判据(用户核对 174820 track2 修正): 真断点 = z 突增(新石头远处出现)
#   且 2D 框位移>80px 或 3D 位移>1200mm (石头消失+新石头出现, 位置大幅跳变)
#   或 帧间隔 > 3 (检测丢失后重新出现)
# 关键: 连续帧的 z 突增也可能是真断点(track2 f281->282, B滚到z2329 后 C在z3679
#   出现, 帧间隔仅1), 需用 2D 框位移(无 SGBM 深度噪声)确认
SPLIT_Z_JUMP_MM = 800.0   # z 突增阈值
SPLIT_BOX_JUMP_PX = 80.0  # 2D 框中心位移阈值
SPLIT_3D_JUMP_MM = 1200.0 # 3D 位移阈值(单帧)
SPLIT_MAX_GAP = 3         # 帧间隔超过此值 -> 断(检测丢失后重新出现)
SPLIT_MIN_PTS = 5         # 段少于 N 点 -> 丢弃(太短不成轨迹)

# ---- 人工覆盖(用户视频核对后的真值) ----
# 自动判据(组合)在噪声数据上无法完美区分 'ID 复用该切' vs '分裂该合':
#   174820 track2 B->C(该切) 与 174256 track1 z突增(该不切) 特征几乎相同
#   (2D 框位移 4px vs 6-9px, z 突增 1350 vs 1175-2151)。故用白名单固化
#   用户确认的案例, 自动判据仅用于未被覆盖的 track。
# 注意: CSV 的 track_id 已由 remap_track_ids.py 重映射为"真石头标号"
#   (174256 4+5 合并为 4; 174820 track2 拆成 2/3, 原3顺延为 4),
#   因此这里所有 track 都整段不切——分割/合并已在 CSV 层完成。
# NO_SPLIT_TRACKS: (视频名, track_id) 整段不切(用户确认一块石头)
NO_SPLIT_TRACKS = {
    ("174256", 1), ("174256", 2), ("174256", 3), ("174256", 4),
    ("174820", 1), ("174820", 2), ("174820", 3), ("174820", 4),
}

# ---- 人工核对后的真实标号（已固化在 tracking_output 的 CSV 里）----
# 174256: 原 track 5 与 track 4 是同一块石头（丢失 15 帧后重现）-> 合并为 4
# 174820: 原 track 2 在 f204 处换成了另一块石头 -> 拆为 2(f<204) / 3(f>=204)，
#         原 track 3 顺延为 4
# 这两处是逐段看视频确认的结论，已经写进 stereo_track_rock.csv；预测端直接用最终
# 编号，不再做一次重映射（重复映射会把 174820 的 track 3 误并进 4）。
# 若直接用 stereo_track.py 的原始输出跑预测，编号会与下表不同，届时需要先修正。
EXPECTED_TRACKS = {
    "174256": {1, 2, 3, 4},
    "174820": {1, 2, 3, 4},
}


def check_track_ids(tracks, name):
    """校验读进来的标号是否已是人工核对后的最终编号；不一致时提示（不中断）。"""
    want = EXPECTED_TRACKS.get(name)
    if want is None:
        return
    got = set(tracks)
    if got != want:
        print(f"[warn] {name}: track_id {sorted(got)} 与核对结果 {sorted(want)} 不一致, "
              f"可能读的是 stereo_track.py 的原始输出（未做人工标号修正）")


def split_track(tid, pts, boxes):
    """把可能混入多块石头的轨迹按物理突变切成真段。

    pts: [(frame, time, x, y, z), ...], boxes: {(frame,tid): (cx,cy)} 2D 框中心
    断点: (z突增且位置跳变) 或 帧间隔过大。返回每段 >= SPLIT_MIN_PTS 点。
    """
    n = len(pts)
    segs = []
    cur = [pts[0]]
    for i in range(1, n):
        p0, p1 = pts[i - 1], pts[i]
        dfr = p1[0] - p0[0]
        dz = p1[4] - p0[4]
        # 2D 框位移(无深度噪声)
        b0 = boxes.get((p0[0], tid))
        b1 = boxes.get((p1[0], tid))
        box_d = float(np.linalg.norm(np.array(b1) - np.array(b0))) if (b0 and b1) else 0.0
        # 3D 位移(单帧)
        d3d = np.sqrt((p1[2] - p0[2]) ** 2 + (p1[3] - p0[3]) ** 2 + (p1[4] - p0[4]) ** 2) / max(dfr, 1)
        if (dz > SPLIT_Z_JUMP_MM and (box_d > SPLIT_BOX_JUMP_PX or d3d > SPLIT_3D_JUMP_MM)) or dfr > SPLIT_MAX_GAP:
            if len(cur) >= SPLIT_MIN_PTS:
                segs.append(cur)
            cur = []
        cur.append(p1)
    if len(cur) >= SPLIT_MIN_PTS:
        segs.append(cur)
    return segs



def paths_for(name):
    d = os.path.join(BASE, f"tracking_output\\video_{name}")
    return (os.path.join(d, "stereo_track_rock.csv"), d)


def predict_track(tid, seg, states):
    """单段预测: 滑动累计方向 + 段平均速度 -> 外推. seg: [(frame,time,x,y,z)]"""
    n = len(seg)
    sm = np.array([s[2][:3] for s in states])          # KF 平滑位置(滤噪)
    # 段内平均速度(消除 SGBM 噪声速度尖峰): v = 累计位移 / 段持续时间
    d_total = sm[-1] - sm[0]
    dt_total = (seg[-1][0] - seg[0][0]) / kp.FPS if len(seg) > 1 else 1.0
    v_avg_mms = np.linalg.norm(d_total) / dt_total if dt_total > 0 else 0.0
    eval_rows = []
    frame_rows = []
    for i in range(kp.MIN_HIST, n):
        # 静止检测: 近 STOP_WINDOW 帧几乎不动 -> 石头已停止, 之后不再预测
        # (快速判据优先: 减速停下时近5帧位移骤降, 提前截断防止预测线乱延伸)
        if i >= STOP_WINDOW_FAST and np.linalg.norm(sm[i] - sm[i - STOP_WINDOW_FAST]) < STOP_DISP_FAST_MM:
            break
        if i >= STOP_WINDOW and np.linalg.norm(sm[i] - sm[i - STOP_WINDOW]) < STOP_DISP_MM:
            break
        fr, _, x, P = states[i][0], states[i][1], states[i][2], states[i][3]
        cur = sm[i]
        # 近期速度(近 LEN_NEAR_WINDOW 帧): 石头减速时自动变小
        jv = max(0, i - LEN_NEAR_WINDOW + 1)
        dv = sm[i] - sm[jv]
        dtv = (seg[i][0] - seg[jv][0]) / kp.FPS if i > jv else 1.0
        v_near_mms = np.linalg.norm(dv) / dtv if dtv > 0 else v_avg_mms
        # 滑动窗口累计方向(窗口内首尾差, 跟随局部方向)
        j0 = max(0, i - CUM_WINDOW + 1)
        cum = cur - sm[j0]
        cum_n = np.linalg.norm(cum)
        cum_dir = cum / cum_n if cum_n > MIN_CUM_DISP_MM else None
        # 方向: 优先用累计方向(落石沿坡面滚, 方向自由度低, 累计方向稳定)。
        # 不再用 KF 方向门控——实测 KF 的 z 速度估计被 SGBM 噪声污染,
        # 常出现方向反了(KF 认为石头远离相机, 实际在靠近), 右边缘/停止段
        # 预测线 147-180° 反向就是它造成的。只有累计位移不足时才退 KF。
        if cum_dir is not None:
            d_use = cum_dir
        else:
            pred_kf, _ = kp.extrapolate(x, P, kp.K_STEPS[-1])
            dk_vec = pred_kf - cur
            dk_n = np.linalg.norm(dk_vec)
            d_use = dk_vec / dk_n if dk_n > 1.0 else np.array([0.0, 0.0, -1.0])
        # 统一的总长度 L_total (对应最远 k): z 钳一次, 3 个预测点按比例分配,
        # 保证 3D 共线 -> 透视投影后 k15->k30->k60 是一条直线, 不会出现
        # "k60 被 z 钳后偏离 k30"导致的折线反弹(用户看到的"撞右边缘反弹").
        k_max = kp.K_STEPS[-1]
        L_total = min(v_avg_mms, v_near_mms) * (k_max / kp.FPS)
        if d_use[2] < 0.0:
            l_max_total = (cur[2] - MIN_Z_MM) / (-d_use[2])  # k_max 时的 z 钳
            if l_max_total < 50.0:
                # 石头已滚到镜头前 (1 帧就穿地), 该帧不再预测
                break
            L_total = min(L_total, l_max_total)
        row = {"frame": fr}
        # 记录预测起点(平滑 3D 中心): 渲染画预测线必须用它当起点,
        # 否则与检测框中心(2D)或原始测量(带噪声)错位 -> 起点到 k15 的连线
        # 与预测轨迹方向大角度偏差, 视觉上"撞墙反弹"(f108 实测 94°)
        row["cur_x"], row["cur_y"], row["cur_z"] = cur
        for k in kp.K_STEPS:
            L = L_total * k / k_max  # 严格共线: 各 k 位移 = d_use * L
            if L < 1.0:
                pred = np.array(seg[i][2:5]) if i < n else cur
            else:
                pred = cur + d_use * L
            row[f"k{k}_x"], row[f"k{k}_y"], row[f"k{k}_z"] = pred
            # 评估(仅当未来帧存在)
            tgt = i + k
            if tgt >= n:
                continue
            actual = np.array(seg[tgt][2:5])
            eval_rows.append((k, np.linalg.norm(pred - actual)))
        # k15 锥主轴(渲染用)
        _, var15 = kp.extrapolate(x, P, kp.K_STEPS[0])
        vals, vecs = np.linalg.eigh(var15)
        axes = vecs * np.sqrt(np.clip(vals, 0, None))[None, :] * 3.0
        for j in range(3):
            row[f"ax{j}_x"], row[f"ax{j}_y"], row[f"ax{j}_z"] = axes[:, j]
        frame_rows.append(row)
    return eval_rows, frame_rows


def main():
    ap = argparse.ArgumentParser(description="轨迹预测: KF 外推 + 累计方向门控")
    ap.add_argument("--name", default=DEFAULT_NAME,
                    help="视频名, 读 tracking_output/video_<name> 下数据")
    args = ap.parse_args()
    CSV_PATH, OUT_DIR = paths_for(args.name)
    EVAL_JSON = os.path.join(OUT_DIR, "prediction_eval.json")
    FRAMES_CSV = os.path.join(OUT_DIR, "prediction_frames.csv")

    tracks = kp.load_tracks(CSV_PATH)
    check_track_ids(tracks, args.name)
    # 2D 框中心(分割判据用, 无 SGBM 深度噪声)
    boxes = {}
    with open(CSV_PATH, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            tid = int(r["track_id"])
            if tid == -1:
                continue
            boxes[(int(r["frame"]), tid)] = ((int(r["x1"]) + int(r["x2"])) / 2,
                                             (int(r["y1"]) + int(r["y2"])) / 2)
    # 轨迹分割(ID 复用修正): 每个 track 可能混入多块石头, 按物理突变切成真段。
    # 跨 track 合并已在 stereo_track.py + 人工核对阶段完成。
    segs_of = {}
    for tid, pts in tracks.items():
        # 白名单: 用户确认整段不切(一块石头)
        if (args.name, tid) in NO_SPLIT_TRACKS:
            segs_of[tid] = [pts] if len(pts) >= SPLIT_MIN_PTS else []
        else:
            segs_of[tid] = split_track(tid, pts, boxes)
    n_seg = sum(len(v) for v in segs_of.values())
    print(f"目标 {len(tracks)} 个 -> 分割成 {n_seg} 段 (ID 复用修正)")
    for tid in sorted(segs_of):
        info = " | ".join(f"[{s[0][0]}-{s[-1][0]} {len(s)}p]" for s in segs_of[tid])
        print(f"  track{tid}: {info}")

    all_rows = []
    per_track = {}
    for tid in sorted(segs_of):
        per_track[tid] = {"n_segments": len(segs_of[tid])}
        for si, seg in enumerate(segs_of[tid]):
            states = kp.kf_filter(seg)
            eval_rows, frame_rows = predict_track(tid, seg, states)
            for r in frame_rows:
                r["track_id"] = tid
                all_rows.append(r)
            for k in kp.K_STEPS:
                sub = [e for e in eval_rows if e[0] == k]
                key = f"k{k}"
                if sub:
                    n_add = len(sub)
                    mae_add = float(np.mean([e[1] for e in sub]) / 1000.0)
                    cur_v = per_track[tid].get(key, {"n": 0, "mae_m": None})
                    if cur_v["mae_m"] is None:
                        cur_v = {"n": n_add, "mae_m": mae_add}
                    else:
                        tot_n = cur_v["n"] + n_add
                        cur_v = {"n": tot_n,
                                 "mae_m": (cur_v["mae_m"] * cur_v["n"] + mae_add * n_add) / tot_n}
                    per_track[tid][key] = cur_v

    # 汇总
    print(f"\n==================== 轨迹预测回测 ({args.name}) ====================")
    summary = {}
    for k in kp.K_STEPS:
        errs = []
        for tid in sorted(segs_of):
            for seg in segs_of[tid]:
                states = kp.kf_filter(seg)
                sm = np.array([s[2][:3] for s in states])
                n = len(seg)
                d_total = sm[-1] - sm[0]
                dt_total = (seg[-1][0] - seg[0][0]) / kp.FPS if n > 1 else 1.0
                v_avg = np.linalg.norm(d_total) / dt_total if dt_total > 0 else 0.0
                for i in range(kp.MIN_HIST, n):
                    if i >= STOP_WINDOW_FAST and np.linalg.norm(sm[i] - sm[i - STOP_WINDOW_FAST]) < STOP_DISP_FAST_MM:
                        break
                    if i >= STOP_WINDOW and np.linalg.norm(sm[i] - sm[i - STOP_WINDOW]) < STOP_DISP_MM:
                        break
                    if i + k >= n:
                        continue
                    cur = sm[i]
                    # 长度 = min(段平均, 近帧速度), 统一按 k_max 做 z 钳(3D 共线)
                    jv = max(0, i - LEN_NEAR_WINDOW + 1)
                    dv = sm[i] - sm[jv]
                    dtv = (seg[i][0] - seg[jv][0]) / kp.FPS if i > jv else 1.0
                    v_near = np.linalg.norm(dv) / dtv if dtv > 0 else v_avg
                    k_max = kp.K_STEPS[-1]
                    L_total = min(v_avg, v_near) * (k_max / kp.FPS)
                    # 方向(cum 优先, KF 兜底)
                    j0 = max(0, i - CUM_WINDOW + 1)
                    cum = cur - sm[j0]
                    cn = np.linalg.norm(cum)
                    if cn > MIN_CUM_DISP_MM:
                        d_use = cum / cn
                        if d_use[2] < 0.0:
                            l_max_total = (cur[2] - MIN_Z_MM) / (-d_use[2])
                            if l_max_total < 50.0:
                                continue
                            L_total = min(L_total, l_max_total)
                        pred = cur + d_use * (L_total * k / k_max)
                    else:
                        pred_kf, _ = kp.extrapolate(states[i][2], states[i][3], k)
                        dkv = pred_kf - cur
                        dkn = np.linalg.norm(dkv)
                        dk = dkv / dkn if dkn > 1.0 else np.array([0.0, 0.0, -1.0])
                        pred = cur + dk * (L_total * k / k_max)
                    errs.append(np.linalg.norm(pred - np.array(seg[i + k][2:5])) / 1000.0)
        if errs:
            summary[f"k{k}"] = {"n": len(errs), "mae_m": float(np.mean(errs))}
            print(f"提前 {k/kp.FPS:.1f}s: n={len(errs):>3}  MAE={np.mean(errs):.3f}m")

    with open(EVAL_JSON, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_track": per_track}, f, ensure_ascii=False, indent=2)
    with open(FRAMES_CSV, "w", encoding="utf-8-sig", newline="") as f:
        cols = ["frame", "track_id"] + [f"cur_{c}" for c in "xyz"] \
               + [f"k{k}_{c}" for k in kp.K_STEPS for c in "xyz"] \
               + [f"ax{j}_{c}" for j in range(3) for c in "xyz"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in sorted(all_rows, key=lambda r: (r["track_id"], r["frame"])):
            w.writerow({c: r.get(c) for c in cols})
    print(f"已保存: {EVAL_JSON}")
    print(f"已保存: {FRAMES_CSV}")


if __name__ == "__main__":
    main()
