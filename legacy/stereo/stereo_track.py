"""YOLO 落石检测 + 双目测距 + 多目标跟踪 + 轨迹可视化。

输入: 一对左右视频（同帧率/同帧数/逐帧对齐）。
输出:
  - stereo_track_{name}.csv   每帧每个目标的 track_id + 像素框 + 左相机系 3D 坐标(mm)
  - stereo_track_{name}_labeled.mp4  可视化：距离分色检测框 + warn 警示 + 轨迹线

多目标跟踪: ultralytics ByteTrack 给每个检测框分配 track_id，多落石各自成轨迹。
距离分色: 远(> Z_FAR)绿色 / 运动(中段)黄色 / 近(< Z_NEAR)红色且编号前加 warn。
轨迹线: 每个 track_id 维护历史中心点，画折线连接。

用法: 在 PyCharm 打开本文件，改 VIDEO_L / VIDEO_R，直接运行。
"""
from pathlib import Path
from os import environ

LEGACY_DIR = Path(environ.get("ROCKFALL_LEGACY", Path(__file__).resolve().parent / "local"))

import csv
import math
import os
import re
from collections import defaultdict, deque

import cv2
import numpy as np
from ultralytics import YOLO

from calib_loader import load_calibration
from rectifier import StereoRectifier
from ranging import StereoRanging

# ---------------- 配置 ----------------
MODEL_PATH = str(Path(__file__).resolve().parents[2] / 'weights' / 'best.pt')
CALIB_PATH = str(Path(__file__).with_name('calib_params.json'))
DEFAULT_VIDEO_L = (str(LEGACY_DIR / 'videos/video_left_20260525_174256.mp4'))
DEFAULT_VIDEO_R = (str(LEGACY_DIR / 'videos/video_right_20260525_174256.mp4'))
VIDEO_L = DEFAULT_VIDEO_L
VIDEO_R = DEFAULT_VIDEO_R
CONF = 0.15          # 检测置信度阈值
TRACKER = "bytetrack.yaml"
MAKE_VIDEO = True    # 是否输出标注视频
OUT_PREFIX = "stereo_track_rock"

Z_FAR = 3000.0       # z > 此值(mm) = 远处 → 绿
Z_NEAR = 2000.0      # z < 此值(mm) = 近处 → 红 + warn；中间 → 黄
TRAJ_LEN = 60        # 轨迹线保留的历史帧数上限（deque 内存上限）
TRAJ_SECONDS = 1.0   # 轨迹线在画面上的存活时长（秒），超过即消失
SPEED_WINDOW = 8     # 测速拟合窗口帧数（抗噪）
SPEED_SMOOTH = 5     # 瞬时速度滑动平均帧数（框上显示更稳）
SPEED_MIN_POINTS = 5 # 测速最少点数门槛（不足不拟合，抑制早期噪声尖峰）
# 分裂段合并：ByteTrack 会把同一目标在丢失后重新分配新 ID，产生多个并列段。
# 判据：① 时间上不重叠的段看端部接续（A 末帧紧接 B 首帧，位置、深度都接近）；
#       ② 治本判据是运动连续性——同一石头丢失后继续按原方向滚，第二段首帧位置
#          可由第一段尾速度外推预测出来（见下方 MERGE_PRED_* 参数）。
# 注：早期用过「段 3D 速度方向一致」分组，但落石全从同一坡面滚下、方向本就一致，
#     方向一致不是同一石头的证据，已弃用。
MERGE_MAX_2D = 40.0   # 端部接续/兜底：两框中心距 ≤ 此值(px)
MERGE_MAX_Z = 1200.0  # 端部接续/兜底：两框深度差 ≤ 此值(mm)
MERGE_FRAME_GAP = 8   # 端部接续：A末帧与B首帧允许的间隙(帧)
# 运动连续性判据（治本核心，取代"速度方向一致"）：
#   同一石头被 ByteTrack 短暂丢失后恢复的两段，第二段的位置应当能从第一段的
#   尾部速度外推预测出来（石头在丢失期间继续按原运动滚动）。
#   不同石头先后滚过（如 174820 track2 A/B），第二块从远处重新出现，
#   与第一块尾部位置完全不衔接（实测外推误差 387px/2898mm）。
#   而同一石头分裂段（如 174256 track4/5）外推误差小（实测 47px/1049mm）。
#   注：落石全从同一坡面滚下，速度方向几乎一致，故"方向一致"不是同一石头的
#   证据；"外推位置能接上"才是（174820 误并就是旧"速度一致"判据造成的）。
MERGE_PRED_PX = 100.0   # 速度外推预测位置 vs 下一段首帧 像素误差阈值
MERGE_PRED_Z = 1500.0   # 同上，深度误差阈值(mm)
TAIL_VEL_N = 6          # 段尾测速窗口(帧)，用丢失前的局部速度外推
MERGE_TIME_GAP = 20        # 两段帧区间必须重叠或间隔 ≤ 此值(帧)。同块石头的分裂段是 ByteTrack
                           # 检测间歇几帧的恢复，必然时间紧密；不同石头的段相隔几十帧以上。
MERGE_MIN_OVERLAP_FRAMES = 8  # 端部接续：A末与B首需重叠/相邻帧数≥此值，避免仅擦肩1-2帧
# 人工权威覆盖：仅当自动判据存在"不同石头在重叠帧同位"的歧义且已肉眼确认时才填。
# 覆盖项为空则纯依赖自动判据。
#   若重跑导致 sid 编号变化，需同步调整此表（键为段sid）。
MANUAL_MERGE = []   # 例如 [(6,7),(7,8)] 是错误分组，已弃用；现靠自动判据

# 异常段删除：落石只会朝相机滚（双目 3D z 单调递减）。某段 z 净趋势显著上升（远离）
# → 不是石头，删。点数太少 / 测距点不足 → 起不到作用，也删。用整段线性拟合的净斜率，
# 而非单帧——远处 SGBM 测距噪声会让真实石头的 z 帧间乱跳，单帧判据会误删。
DELETE_POINTS_MIN = 5   # 段点数少于此 → 删
Z_TREND_MIN      = 5    # z 有效点数少于此 → 删（含 z 全 None 的段）
Z_RISE_SLOPE     = 20.0 # 段 z 线性拟合净斜率(mm/帧) > 此值 → 删（↑=远离=异常）
STAT_VMIN         = 1.5  # 静止背景：段平均移动速度(px/帧) < 此值 → 非逼近落石 → 删
CHAIN_X_JUMP     = 80.0 # 并行石判定：两段重叠帧中心x差 > 此值(px) → 同时刻两框、不同石头 → 禁止合并

# 人检测过滤：模型只认落石、会把蹲着/站立的人误检成落石（z 趋势/宽高比都难区分）。
# 用 COCO 预训练 yolov8s.pt 检出 person(类0)，落石框中心落在人框内 → 判为人的一部分，丢弃。
# 中心包含判据：真石头即使紧贴人，中心点也在人框外，不易误伤。
PERSON_MODEL_PATH = str(Path(__file__).resolve().parents[2] / 'weights' / 'yolov8s.pt')
PERSON_CONF     = 0.25   # 人检测置信度阈值（低一些防漏检远处小人）
PERSON_FILTER   = True   # 是否开启人误检过滤
# --------------------------------------


def out_dirname(video_l):
    """从左视频文件名推导输出子目录名（去 video_left_ 前缀，去掉扩展名）。"""
    base = os.path.basename(video_l)
    # 取文件末尾的时间戳（如 174820，排除前面的日期数字），做唯一目录标识
    m = re.search(r"_(\d{6})\.\w+$", base)
    if m:
        return f"video_{m.group(1)}"
    stem = re.sub(r"video_left_", "", os.path.splitext(base)[0])
    return f"video_{stem}"


OUT_DIR = os.path.join("tracking_output", out_dirname(VIDEO_L))
os.makedirs(OUT_DIR, exist_ok=True)

# 每个 track_id 一种固定颜色（仅用于框更醒目时，但优先用距离色；轨迹线用它）
_TRACK_COLORS = [
    (0, 255, 255), (255, 0, 255), (255, 255, 0), (0, 165, 255),
    (128, 0, 128), (255, 0, 0), (0, 255, 0), (0, 0, 255),
]


def color_by_z(z):
    """按距离给检测框着色（BGR）。"""
    if z is None:
        return (200, 200, 200)      # 测距失败 → 灰
    if z > Z_FAR:
        return (0, 255, 0)          # 远 → 绿
    if z < Z_NEAR:
        return (0, 0, 255)          # 近 → 红
    return (0, 255, 255)            # 中 → 黄


def label_of(tid, z, conf):
    """生成框上文字：近处红色目标编号前加 warn；显示置信度而非距离。"""
    txt = f"#{tid}"
    if z is not None and z < Z_NEAR:
        txt = f"warn #{tid}"
    txt += f" {conf:.2f}"
    return txt


def speed_3d(traj_pts, fps, window=SPEED_WINDOW, min_points=SPEED_MIN_POINTS):
    """用最近 window 帧的 3D 质心做最小二乘线性拟合，取斜率合成速度。

    traj_pts: [(frame, x_mm, y_mm, z_mm), ...] 按帧排序（仅测距成功帧）
    返回 speed_m_s；可用点数不足 min_points 时返回 None（避免早期帧噪声尖峰）。
    """
    if len(traj_pts) < min_points:
        return None
    pts = traj_pts[-window:]
    if len(pts) < min_points:
        return None
    f = np.array([p[0] for p in pts], dtype=np.float64)
    x = np.array([p[1] for p in pts], dtype=np.float64)
    y = np.array([p[2] for p in pts], dtype=np.float64)
    z = np.array([p[3] for p in pts], dtype=np.float64)
    A = np.vstack([f, np.ones_like(f)]).T
    kx, _ = np.linalg.lstsq(A, x, rcond=None)[0]
    ky, _ = np.linalg.lstsq(A, y, rcond=None)[0]
    kz, _ = np.linalg.lstsq(A, z, rcond=None)[0]
    # 斜率单位 mm/帧；×fps(帧/s) → mm/s；÷1000 → m/s
    return math.sqrt(kx * kx + ky * ky + kz * kz) * fps / 1000.0


DEBUG_MERGE = False  # 打印合并决策（True 便于诊断误并，成品关掉保持输出干净）
MERGE_ENABLED = True # 是否执行分裂段合并（False 则保留原始 8 段编号，用于分析）
DEBUG_RAW = False  # 诊断原始段用（True 打印不合并；2 额外 return）


def merge_split_tracks(rows):
    """把 ByteTrack 分裂出的多个段合并成同一目标，返回 {原sid: 合并后sid}。

    两级合并：
      A. 自动判据（处理未人工确认的段）：
         1) 帧级同位：两段存在差≤1 帧、中心距≤MERGE_MAX_2D、深度差≤MERGE_MAX_Z 的点对
            → 同一时刻框着同一块石头 → 合并。
         2) 端部接续：帧区间接续（间隙≤MERGE_FRAME_GAP）且端点位置、深度都接近。
      B. 人工权威覆盖（MANUAL_MERGE）：
         自动判据无法区分"不同石头在重叠帧同位"（如 S7 停在 {4,5} 的停靠点），
         此歧义仅肉眼可解。人工分组直接覆写，即使自动判据误并把某段并错，也会被拆回。
    """
    # ---- 按原sid聚合段点（含每帧 z）----
    seg_pts = {}      # sid -> [(frame, cx, cy, z_or_None)]
    seg_f0, seg_f1 = {}, {}
    for r in rows:
        sid = r["track_id"]
        if sid == -1:
            continue
        f = r["frame"]
        cx, cy = (r["x1"] + r["x2"]) // 2, (r["y1"] + r["y2"]) // 2
        try:
            z = float(r["z_mm"])
        except (TypeError, ValueError):
            z = None
        seg_pts.setdefault(sid, []).append((f, cx, cy, z))
        if sid not in seg_f0 or f < seg_f0[sid]:
            seg_f0[sid] = f
        if sid not in seg_f1 or f > seg_f1[sid]:
            seg_f1[sid] = f

    def to_z(s):
        try:
            return float(s)
        except (TypeError, ValueError):
            return None

    sids = sorted(seg_pts)

    # ---- A. 自动判据：段 3D 速度向量一致性（+ 端部接续兜底）----
    def frame_pts(sid):
        return {int(p[0]): p for p in seg_pts[sid]}

    def pix(p, q):
        return ((p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2) ** 0.5

    def zdiff(p, q):
        if p[3] is None or q[3] is None:
            return None
        return abs(p[3] - q[3])

    def vel_vector(sid):
        """用某段全部测距成功点线性拟合速度向量 (vx,vy,vz)，单位 px/帧,px/帧,mm/帧。"""
        pts = sorted([p for p in seg_pts[sid] if p[3] is not None], key=lambda p: p[0])
        if len(pts) < 5:
            return None
        f = np.array([p[0] for p in pts], dtype=np.float64)
        mx = np.array([p[1] for p in pts], dtype=np.float64)   # cx
        my = np.array([p[2] for p in pts], dtype=np.float64)   # cy
        mz = np.array([p[3] for p in pts], dtype=np.float64)   # z_mm
        A = np.vstack([f, np.ones_like(f)]).T
        vx = np.linalg.lstsq(A, mx, rcond=None)[0][0]
        vy = np.linalg.lstsq(A, my, rcond=None)[0][0]
        vz = np.linalg.lstsq(A, mz, rcond=None)[0][0]
        return np.array([vx, vy, vz])

    def tail_vel(sid, n=TAIL_VEL_N):
        """用段尾最近 n 个测距成功点线性拟合速度向量（丢失前的局部运动）。"""
        pts = sorted([p for p in seg_pts[sid] if p[3] is not None], key=lambda p: p[0])
        if len(pts) < 3:
            return None
        ps = pts[-n:]
        f = np.array([p[0] for p in ps], dtype=np.float64)
        mx = np.array([p[1] for p in ps], dtype=np.float64)
        my = np.array([p[2] for p in ps], dtype=np.float64)
        mz = np.array([p[3] for p in ps], dtype=np.float64)
        A = np.vstack([f, np.ones_like(f)]).T
        try:
            vx = np.linalg.lstsq(A, mx, rcond=None)[0][0]
            vy = np.linalg.lstsq(A, my, rcond=None)[0][0]
            vz = np.linalg.lstsq(A, mz, rcond=None)[0][0]
        except np.linalg.LinAlgError:
            return None
        return np.array([vx, vy, vz])

    def speed(vec):
        return float(np.linalg.norm(vec))

    def motion_continuity(a, b):
        """运动连续性判据（治本核心）：
        若 A 在前 B 在后，用 A 尾速度外推 gap 帧，预测 B 首位置；
        误差 ≤ MERGE_PRED_PX / MERGE_PRED_Z → 同一石头（丢失期间按原运动继续滚）。
        返回 (是否连续, 误差描述) 供调试。
        """
        # 确定先后：仅当两段帧区间完全无交集时才判"前后"（有交集交给帧级同位判据）。
        # 注意不能用 seg_f1[b]>=seg_f0[a] 判重叠——对任何"a在前b在后"都成立，
        # 会把真正需要运动连续性判断的前后段（如 174256 track4->track5）误判为重叠。
        if max(seg_f0[a], seg_f0[b]) <= min(seg_f1[a], seg_f1[b]):
            return False, "时间重叠(交帧级同位)"
        if seg_f1[a] < seg_f0[b]:
            prev, nxt = a, b
        else:
            prev, nxt = b, a
        gap = seg_f0[nxt] - seg_f1[prev]
        if gap <= 0 or gap > MERGE_TIME_GAP:
            return False, f"gap={gap} 超限"
        v = tail_vel(prev)
        if v is None:
            return False, "尾速度不足"
        pe = seg_pts[prev][-1]   # 前段末帧 (f, cx, cy, z)
        ns = seg_pts[nxt][0]     # 后段首帧
        # 外推: 从 prev 末帧位置 + 尾速度 * gap
        pred_cx = pe[1] + v[0] * gap
        pred_cy = pe[2] + v[1] * gap
        pred_z = (pe[3] + v[2] * gap) if pe[3] is not None else None
        err_px = ((pred_cx - ns[1]) ** 2 + (pred_cy - ns[2]) ** 2) ** 0.5
        err_z = abs(pred_z - ns[3]) if (pred_z is not None and ns[3] is not None) else 0.0
        ok = err_px <= MERGE_PRED_PX and err_z <= MERGE_PRED_Z
        desc = f"gap={gap} 尾速({v[0]:.1f},{v[1]:.1f},{v[2]:.0f}) 外推({pred_cx:.0f},{pred_cy:.0f},z{pred_z:.0f}) vs 实际({ns[1]},{ns[2]},z{ns[3]}) 误差{err_px:.0f}px/{err_z:.0f}mm"
        return ok, desc

    def same_object(a, b):
        # 时间邻近门限：同块石头的分裂段是 ByteTrack 检测间歇几帧的恢复，帧区间必重叠/紧邻；
        # 不同石头的段相隔几十帧以上。先卡这个，避免把不同时间的石头并一块。
        fa0, fa1 = seg_f0[a], seg_f1[a]
        fb0, fb1 = seg_f0[b], seg_f1[b]
        gap = max(fa0 - fb1, fb0 - fa1)   # >0 = 两段间隔帧数，<0 = 重叠帧数
        if gap > MERGE_TIME_GAP:
            return False
        # 帧级同位 vs 并行桥接：两段在重叠帧的中心 x 差。
        #   同石分裂段：ByteTrack 丢失后恢复，重叠帧同位（dx≈0）（#20/#37 同位到像素级, 铁证）。
        #   并行两颗石：重叠帧同框但 x 差显著（#13/#20 并行, dx 44→190px 递增）→ 不该合并。
        # 用重叠帧「最大 dx」区分：>CHAIN_X_JUMP 判为并行石，禁止合并；≈0 判为同石分裂，允许。
        if gap <= MERGE_TIME_GAP:
            maxdx = None
            for fr in range(max(seg_f0[a], seg_f0[b]), min(seg_f1[a], seg_f1[b]) + 1):
                pa, pb = frame_pts(a).get(fr), frame_pts(b).get(fr)
                if pa is not None and pb is not None:
                    d = abs(pa[1] - pb[1])
                    if maxdx is None or d > maxdx:
                        maxdx = d
            if maxdx is not None and maxdx > CHAIN_X_JUMP:
                if DEBUG_MERGE:
                    print(f"    [{a},{b}] 重叠帧最大dx={maxdx:.0f}>{CHAIN_X_JUMP} -> 并行石,禁止并")
                return False
        va, vb = vel_vector(a), vel_vector(b)
        # 帧级同位：两段存在连续多帧「中心距≤MERGE_MAX_2D 且 深度差≤MERGE_MAX_Z」，说明
        # 同一时刻框着同一块石头。已拆分的链节点可能恰好擦肩 → 用≥MERGE_MIN_OVERLAP_FRAMES 避开瞬时擦肩。
        # 注：原实现 frame_pts() 定义却未调用，导致帧级同位判据从未生效（#1B/#2 同位却未并）。
        ovl_A, ovl_B = set(), set()
        for fr in range(max(seg_f0[a], seg_f0[b]), min(seg_f1[a], seg_f1[b]) + 1):
            pa, pb = frame_pts(a).get(fr), frame_pts(b).get(fr)
            if pa is None or pb is None:
                continue
            if pix(pa, pb) <= MERGE_MAX_2D:
                dz = zdiff(pa, pb)
                if dz is None or dz <= MERGE_MAX_Z:
                    ovl_A.add(fr); ovl_B.add(fr)
        overlap_frames = min(len(ovl_A), len(ovl_B))
        if overlap_frames >= MERGE_MIN_OVERLAP_FRAMES:
            if DEBUG_MERGE:
                print(f"    [{a},{b}] 帧级同位: 重叠{overlap_frames}帧≥{MERGE_MIN_OVERLAP_FRAMES} (帧gap={gap})")
            return True
        # 运动连续性（治本核心判据）：同一石头丢失后恢复，第二段位置可由第一段尾速度外推预测。
        # 取代旧"速度方向一致"判据——落石全从同一坡面滚下、方向一致，方向一致不是同一石头
        # 的证据；外推位置能接上才是（174820 误并就是旧判据造成的，174256 漏并此判据可救）。
        mc_ok, mc_desc = motion_continuity(a, b)
        if DEBUG_MERGE:
            print(f"    [{a},{b}] 运动连续性: {'通过' if mc_ok else '不通过'} ({mc_desc})")
        if mc_ok:
            return True
        # 端部接续兜底：A末与B首（或反之）帧相邻且位置/深度接近（用于目标暂离再回来）
        for (pa, pb) in ((seg_pts[a][-1], seg_pts[b][0]), (seg_pts[b][-1], seg_pts[a][0])):
            gap2 = abs(pb[0] - pa[0])
            if gap2 <= MERGE_FRAME_GAP and pix(pa, pb) <= MERGE_MAX_2D:
                dz = zdiff(pa, pb)
                if dz is None or dz <= MERGE_MAX_Z:
                    if DEBUG_MERGE:
                        print(f"    [{a},{b}] 端部接续: gap={gap2} pix={pix(pa,pb):.1f} dz={dz}")
                    return True
        return False

    parent = {s: s for s in sids}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for a in sids:
        for b in sids:
            if a >= b:
                continue
            if same_object(a, b):
                if DEBUG_MERGE:
                    print(f"  [auto] union({a},{b})")
                union(a, b)

    # ---- B. 人工权威覆盖：把人工分组建成并查集，覆写自动结果 ----
    manual_set = set()
    mp = {s: s for s in sids}
    def mfind(x):
        while mp[x] != x:
            mp[x] = mp[mp[x]]
            x = mp[x]
        return x
    for a, b in MANUAL_MERGE:
        if a in mp and b in mp:
            manual_set.add(a); manual_set.add(b)
            ra, rb = mfind(a), mfind(b)
            if ra != rb:
                mp[max(ra, rb)] = min(ra, rb)

    # 最终分组：人工段的归人工根；非人工段归自动根，但剔除人工段（防止人工段残留在自动组里）
    groups = {}
    for s in sids:
        if s in manual_set:
            key = ("m", mfind(s))
        else:
            key = ("a", find(s))
        groups.setdefault(key, []).append(s)

    if DEBUG_MERGE:
        print("  自动联合:", {s: find(s) for s in sids})
        print("  手动联合:", {s: (mfind(s) if s in manual_set else None) for s in sids})
        print("  未合并原始分组:", groups)

    # 重新编号：按各组首帧最小者排序，从1起
    members = sorted(groups.values(), key=lambda g: min(seg_f0[s] for s in g))
    final_id = {}
    for idx, g in enumerate(members, 1):
        for s in g:
            final_id[s] = idx
    if DEBUG_MERGE:
        print("  合并分组:", [f"{{{','.join(map(str, g))}}}" for g in members])
    return final_id


def remove_abnormal_tracks(rows):
    """删除不符合常理的段（规则1），返回过滤后的 rows。

    落石只会朝相机滚 → 双目 3D z 单调递减。反之 z 净趋势上升（远离）或全无 z /
    点数太少的段，不是有效落石，删掉。用整段线性拟合净斜率而非单帧，避免远处
    SGBM 测距噪声误杀真实石头。每个被删段打印原因，供肉眼复核。
    """
    by_tid = {}
    for r in rows:
        tid = r["track_id"]
        if tid == -1:
            continue
        by_tid.setdefault(tid, []).append(r)

    drop = set()   # 被删 track_id
    reasons = {}
    for tid, rs in sorted(by_tid.items()):
        if len(rs) < DELETE_POINTS_MIN:
            drop.add(tid); reasons[tid] = f"点数不足({len(rs)}<{DELETE_POINTS_MIN})"
            continue
        zs = [float(r["z_mm"]) for r in rs if r["z_mm"] != ""]
        if len(zs) < Z_TREND_MIN:
            drop.add(tid); reasons[tid] = f"测距点不足({len(zs)}<{Z_TREND_MIN})"
            continue
        frames = np.array([float(r["frame"]) for r in rs if r["z_mm"] != ""], dtype=np.float64)
        z = np.array(zs, dtype=np.float64)
        A = np.vstack([frames, np.ones_like(frames)]).T
        slope = np.linalg.lstsq(A, z, rcond=None)[0][0]
        if slope > Z_RISE_SLOPE:
            drop.add(tid); reasons[tid] = f"z 净上升(斜率{slope:+.1f}/{Z_RISE_SLOPE} mm/帧)"
            continue
        # 静止背景：段平均移动速度(px/帧) < STAT_VMIN → 场景背景固定物（花岗岩/墙脚），非落石，删。
        # 用「净位移 / 帧跨度」算平均速度，而非跨度/净位移——背景石围绕固定点抖动（首尾帧被
        # 测距毛刺干扰时净位移不稳定），而速度抗抖动。实测：背景花岗岩 |v|=0.37 px/帧，真石均
        # ≥3.19 px/帧，差一个数量级。速度显著低 → 非逼近落石，删。
        fcs = sorted(int(r["frame"]) for r in rs)
        xcs = [int(r["x1"]) + (int(r["x2"]) - int(r["x1"])) // 2 for r in sorted(rs, key=lambda r: int(r["frame"]))]
        ycs = [(int(r["y1"]) + int(r["y2"])) // 2 for r in sorted(rs, key=lambda r: int(r["frame"]))]
        nf = max(fcs) - min(fcs)
        if nf > 0:
            vx = abs(xcs[-1] - xcs[0]) / nf
            vy = abs(ycs[-1] - ycs[0]) / nf
            vmag = (vx * vx + vy * vy) ** 0.5
            if vmag < STAT_VMIN:
                drop.add(tid); reasons[tid] = (
                    f"静止背景(速度{vmag:.2f}<{STAT_VMIN} px/帧)"
                )

    kept = [r for r in rows if r["track_id"] not in drop]
    if drop:
        print("  [delete 异常段]")
        for tid in sorted(drop):
            rs = by_tid[tid]
            fs = [int(r["frame"]) for r in rs]
            zs = [float(r["z_mm"]) for r in rs if r["z_mm"] != ""]
            zr = f"{min(zs):.0f}~{max(zs):.0f}" if zs else "None"
            print(f"    #{tid}: {len(rs)} 点, 帧 {min(fs)}-{max(fs)}, z {zr}  -> {reasons[tid]}")
        print(f"    共删 {len(drop)} 段, 剩 {len({r['track_id'] for r in kept if r['track_id']!=-1})} 段")
    else:
        print("  [delete] 无异常段")
    return kept


def build_person_model():
    """加载 COCO 预训练模型用于检人（类0=person）。失败则返回 None 并禁用过滤。"""
    if not PERSON_FILTER:
        return None
    try:
        return YOLO(PERSON_MODEL_PATH)
    except Exception as e:
        print(f"  [person] 加载人模型失败，禁用过滤: {e}")
        return None


def person_boxes(model, frame, conf=PERSON_CONF):
    """返回 frame 上检出人物的框列表 [(x1,y1,x2,y2), ...]。"""
    if model is None:
        return []
    try:
        r = model.predict(frame, imgsz=640, conf=conf, classes=[0], verbose=False)[0]
        return [(int(b.xyxy[0][0]), int(b.xyxy[0][1]), int(b.xyxy[0][2]), int(b.xyxy[0][3]))
                for b in r.boxes]
    except Exception:
        return []


def _overlap(a, b):
    """两框相交面积 / 较小框面积。0 表示无重叠。"""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ox = max(0, min(ax2, bx2) - max(ax1, bx1))
    oy = max(0, min(ay2, by2) - max(ay1, by1))
    inter = ox * oy
    area = min((ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1))
    if area <= 0:
        return 0.0
    return inter / area


def is_any_person(bbox, person_boxes):
    """落石框与任一人物框是否有实际重叠（>0 即可）→ 判为人的一部分。

    原判据只看"落石框中心是否落入人框"，当落石框紧贴人框边缘（中心差几
    px 落在框外）时会漏判而放走误检——174256 f360-374 弯腰扫地的人就是这样
    漏成 #5。改为框与框的 IoU 重叠判据，只要落石框有部分压在人框上就删。
    """
    for pb in person_boxes:
        if _overlap(bbox, pb) > 0.0:
            return True
    return False


def build_stereo():
    calib = load_calibration(CALIB_PATH)
    rectifier = StereoRectifier(calib)
    # 环境无 opencv-contrib(WLS)，use_wls=False 走基础 SGBM
    ranging = StereoRanging(rectifier, use_wls=False)
    return calib, rectifier, ranging


def render_merged_video(video_path, rows, fps, n, out_path):
    """用合并后的 rows 重画标注视频（单目标单框 + 1秒轨迹线）。"""
    cap = cv2.VideoCapture(video_path)
    ok, frame0 = cap.read()
    if not ok:
        print("标注视频渲染失败：无法读取左视频")
        return
    h, w = frame0.shape[:2]
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    # 按合并后 track_id 聚合：每帧框 + 整段轨迹（frame, cx, cy）
    by_frame = defaultdict(list)
    traj = defaultdict(list)
    for r in rows:
        sid = r["track_id"]
        if sid == -1:
            continue
        f = int(r["frame"])
        by_frame[f].append(r)
        cx = (int(r["x1"]) + int(r["x2"])) // 2
        cy = (int(r["y1"]) + int(r["y2"])) // 2
        traj[sid].append((f, cx, cy))
    for s in traj:
        traj[s].sort()

    # 每个合并目标固定颜色
    palette = list(_TRACK_COLORS)
    tcol = {}
    for idx, s in enumerate(sorted(traj)):
        tcol[s] = palette[idx % len(palette)]

    traj_frames = max(1, round(TRAJ_SECONDS * fps))   # 1 秒存活
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    for i in range(n):
        ok, left = cap.read()
        if not ok:
            break
        # 轨迹线（只留 1 秒内）。下界 0：禁止把未来帧(f>i)的点提前画出来——
        # 渲染阶段已知整段轨迹，若只判断 i-f<=traj_frames，未来点 i-f 为负恒成立。
        for s, pts in traj.items():
            line = [(cx, cy) for (f, cx, cy) in pts if 0 <= i - f <= traj_frames]
            if len(line) < 2:
                continue
            c = tcol[s]
            for k in range(1, len(line)):
                alpha = k / len(line)
                thickness = max(1, int(3 * alpha))
                cv2.line(left, line[k - 1], line[k], c, thickness)
        # 本帧检测框：同帧同编号可能有多框（分裂段残留在同一帧），只画置信度最高的一框
        best = {}
        for r in by_frame.get(i, []):
            sid = r["track_id"]
            if sid == -1:
                continue
            conf = float(r["conf"])
            if sid not in best or conf > best[sid]["conf"]:
                best[sid] = r
        for sid, r in best.items():
            x1, y1, x2, y2 = int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])
            try:
                z = float(r["z_mm"])
            except (TypeError, ValueError):
                z = None
            color = color_by_z(z)
            cv2.rectangle(left, (x1, y1), (x2, y2), color, 2)
            txt = label_of(sid, z, float(r["conf"]))
            if r["speed_m_s"] != "":
                txt += f"  {float(r['speed_m_s']):.1f} m/s"
            cv2.putText(left, txt, (x1, max(10, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(left, f"frame {i}/{n}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        writer.write(left)
    cap.release()
    writer.release()


def main():
    # 命令行覆盖视频路径: python stereo_track.py --video-l X --video-r Y
    import argparse
    ap = argparse.ArgumentParser(description="YOLO 落石检测 + 双目测距 + 跟踪")
    ap.add_argument("--video-l", default=None, help="左视频路径(覆盖默认)")
    ap.add_argument("--video-r", default=None, help="右视频路径(覆盖默认)")
    ap.add_argument("--no-video", action="store_true", help="不渲染标注视频")
    args = ap.parse_args()
    if args.video_l:
        globals()["VIDEO_L"] = args.video_l
    if args.video_r:
        globals()["VIDEO_R"] = args.video_r
    if args.no_video:
        globals()["MAKE_VIDEO"] = False
    globals()["OUT_DIR"] = os.path.join("tracking_output", out_dirname(VIDEO_L))
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"左视频: {VIDEO_L}\n输出目录: {OUT_DIR}")

    model = YOLO(MODEL_PATH)
    person_model = build_person_model()   # None 则禁用过滤
    if person_model is not None:
        print("  [person] 已加载人检测模型, 落石框中心落入人框将被过滤")
    calib, rectifier, ranging = build_stereo()

    cap_l = cv2.VideoCapture(VIDEO_L)
    cap_r = cv2.VideoCapture(VIDEO_R)
    if not cap_l.isOpened() or not cap_r.isOpened():
        print("视频打开失败，检查 VIDEO_L / VIDEO_R 路径")
        return

    fps = cap_l.get(cv2.CAP_PROP_FPS) or 30.0
    n_l = int(cap_l.get(cv2.CAP_PROP_FRAME_COUNT))
    n_r = int(cap_r.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"左视频 {n_l} 帧 / 右视频 {n_r} 帧, fps={fps:.2f}")
    if n_l != n_r:
        print("⚠️ 左右视频帧数不一致，按较短者处理")
    n = min(n_l, n_r)

    # 轨迹历史: track_id -> deque[(cx, cy), ...]
    traj = defaultdict(lambda: deque(maxlen=TRAJ_LEN))
    traj3d = defaultdict(list)   # track_id -> [(frame, x_mm, y_mm, z_mm), ...] 仅测距成功帧
    speed_hist = defaultdict(lambda: deque(maxlen=SPEED_SMOOTH))  # 瞬时速度平滑
    tid_map = {}           # ByteTrack tid -> 顺序编号(按首次出现顺序, 从1起)
    tid_counter = 0

    rows = []
    for i in range(n):
        ok_l, left = cap_l.read()
        ok_r, right = cap_r.read()
        if not ok_l or not ok_r:
            break

        r = model.track(left, imgsz=640, conf=CONF, persist=True,
                        tracker=TRACKER, verbose=False)[0]
        boxes = r.boxes

        # 人误检过滤: 每帧在左图检 person(类0)，落石框中心落入人框则丢弃该框
        pboxes = person_boxes(person_model, left)

        t = i / fps
        # 先收集本帧有效目标，再更新轨迹历史
        active_tids = set()
        frame_res = []
        for box in boxes:
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
            conf = float(box.conf[0])
            tid = int(box.id) if box.id is not None else -1
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            if is_any_person((x1, y1, x2, y2), pboxes):
                continue   # 落石框中心落入人框 → 视为人误检，整框丢弃
            res = ranging.range_bbox(left, right, (x1, y1, x2, y2))
            frame_res.append((tid, x1, y1, x2, y2, cx, cy, conf, res))
            if tid != -1:
                active_tids.add(tid)
                if tid not in tid_map:
                    tid_counter += 1
                    tid_map[tid] = tid_counter          # 从1起, 按出现顺序
                sid = tid_map[tid]
                traj[sid].append((i, cx, cy))
                if res is not None:
                    traj3d[sid].append((i, res["x"], res["y"], res["z"]))
                    sp = speed_3d(traj3d[sid], fps)
                    if sp is not None:
                        speed_hist[sid].append(sp)

        for tid, x1, y1, x2, y2, cx, cy, conf, res in frame_res:
            sid = tid_map.get(tid, -1)     # ByteTrack tid -> 顺序编号
            z = res["z"] if res else None
            cur_speed = None
            if sid in speed_hist and speed_hist[sid]:
                cur_speed = sum(speed_hist[sid]) / len(speed_hist[sid])
            rows.append({
                "frame": i, "time_s": round(t, 4),
                "track_id": sid,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "conf": round(conf, 4),
                "x_mm": round(res["x"], 1) if res else "",
                "y_mm": round(res["y"], 1) if res else "",
                "z_mm": round(z, 1) if z is not None else "",
                "speed_m_s": round(cur_speed, 2) if cur_speed is not None else "",
            })

        if (i + 1) % 30 == 0:
            print(f"  已处理 {i + 1}/{n} 帧, 累计框 {len(rows)}")

    cap_l.release(); cap_r.release()

    if DEBUG_RAW:
        # 诊断模式：只打印原始 ByteTrack 段划分（不做 remove/split/merge），看清真实有几颗石头
        rawby = {}
        for r in rows:
            if r["track_id"] == -1:
                continue
            rawby.setdefault(r["track_id"], []).append(r)
        print("===== RAW ByteTrack 段 (未处理) =====")
        for tid in sorted(rawby, key=int):
            rs = sorted(rawby[tid], key=lambda r: int(r["frame"]))
            fs = [int(r["frame"]) for r in rs]
            cx = [(int(r["x1"]) + int(r["x2"])) // 2 for r in rs]
            zs = [r["z_mm"] for r in rs if r["z_mm"]]
            zr = f"{min(float(x) for x in zs):.0f}~{max(float(x) for x in zs):.0f}" if zs else "None"
            print(f"  #{tid}: {len(rs)}点 帧{fs[0]}-{fs[-1]} x{cx[0]}→{cx[-1]} z {zr}")
        if DEBUG_RAW == 2:
            return

    # 规则1：先删除不符合常理的段（z 净上升/点数不足/静止背景），再合并。
    # 先删——避免假石头碎片污染后续合并；再合并——ByteTrack 分裂段按帧级同位/速度一致并回同目标。
    if DELETE_POINTS_MIN or Z_TREND_MIN or Z_RISE_SLOPE or STAT_VMIN > 0:
        rows = remove_abnormal_tracks(rows)

    # 合并 ByteTrack 分裂出的段：{原sid: 合并后sid}，并改写 rows 的 track_id
    if MERGE_ENABLED:
        final_id = merge_split_tracks(rows)
        for r in rows:
            if r["track_id"] != -1 and r["track_id"] in final_id:
                r["track_id"] = final_id[r["track_id"]]
    else:
        print("[merge off] 保留原始段编号，不做分裂合并")

    out_csv = os.path.join(OUT_DIR, f"{OUT_PREFIX}.csv")
    fieldnames = ["frame", "time_s", "track_id", "x1", "y1", "x2", "y2",
                  "conf", "x_mm", "y_mm", "z_mm", "speed_m_s"]
    # 合并后同帧同编号可能残留多框（如 ByteTrack 交接瞬间两段桥接各出一框）。
    # 与视频端一致：同一 (frame, track_id) 只留置信度最高的一框，保证 CSV 单目标单框。
    dedup = {}
    order = []
    for r in rows:
        if r["track_id"] == -1:
            continue
        key = (int(r["frame"]), int(r["track_id"]))
        if key not in dedup:
            dedup[key] = r
            order.append(key)
            continue
        if float(r["conf"]) > float(dedup[key]["conf"]):
            dedup[key] = r
    rows = [dedup[k] for k in (order if True else [])]   # 保持原顺序
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader(); w.writerows(rows)

    # 用合并后的 rows 渲染标注视频（单目标单框 + 1秒轨迹）
    if MAKE_VIDEO:
        out_video = os.path.join(OUT_DIR, f"{OUT_PREFIX}_labeled.mp4")
        render_merged_video(VIDEO_L, rows, fps, n, out_video)
        print(f"标注视频(合并后): {out_video}")

    n_ok = sum(1 for r in rows if r["z_mm"] != "")
    print("\n========== 完成 ==========")
    print(f"总检测框: {len(rows)}, 测距成功: {n_ok} ({n_ok / max(len(rows), 1):.0%})")
    if rows:
        tids = sorted({r["track_id"] for r in rows if r["track_id"] != -1})
        print(f"独立目标 track_id: {tids}")
        for tid in tids:
            tr = [r for r in rows if r["track_id"] == tid]
            zs = [r["z_mm"] for r in tr if r["z_mm"] != ""]
            print(f"  #{tid}: {len(tr)} 点, 帧 {min(r['frame'] for r in tr)}-{max(r['frame'] for r in tr)}"
                  + (f", z {min(zs)}~{max(zs)}mm" if zs else ""))
            if len(traj3d[tid]) >= 2:
                avg = speed_3d(traj3d[tid], fps, window=len(traj3d[tid]))
                if avg is not None:
                    print(f"       平均速度 {avg:.2f} m/s")
    print(f"CSV: {out_csv}")
    if MAKE_VIDEO:
        print(f"标注视频: {os.path.join(OUT_DIR, OUT_PREFIX + '_labeled.mp4')}")


if __name__ == "__main__":
    main()
