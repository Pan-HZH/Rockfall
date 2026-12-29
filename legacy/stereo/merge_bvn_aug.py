"""合并落石数据集 -> datasets/bvn_aug

来源：
  - bvn 现有 train 165 张（已补标，多边形+检测框混合）-> 全部转检测框
  - v1 train 185 张（检测框，类别 stone=id0）-> 直接用
  - v5 全新 train 274 张（不在 bvn 的，含 43 空标签背景帧）-> 多边形转检测框
验证集：
  - bvn val 21 + v1 valid 52 + v1 test 26 = 99 张
文件名统一加来源前缀（bvn_/v1_/v5_），避免跨来源同名冲突。
"""
from pathlib import Path
from os import environ

LEGACY_DIR = Path(environ.get("ROCKFALL_LEGACY", Path(__file__).resolve().parent / "local"))

import hashlib
import os
import shutil

SRC_BVN = str(LEGACY_DIR / 'datasets/bvn')
SRC_V1 = str(LEGACY_DIR / 'Rockfall.v1i.yolov8')
SRC_V5 = str(LEGACY_DIR / 'rockfall.v5i.yolov8')
DST = str(LEGACY_DIR / 'datasets/bvn_aug')

# Windows 路径长度保护：超过 200 字符的文件名截断（保留前缀+hash），避免 260 限制
MAX_NAME_LEN = 120


def shorten_name(prefix, name):
    """若文件名过长，截断为 前缀_短hash_扩展名。返回新文件名"""
    stem, ext = os.path.splitext(name)
    new = f"{prefix}_{stem}.{ext.lstrip('.')}"
    if len(os.path.join(DST, "train", "images", new)) < 200:
        return new
    h = hashlib.md5(name.encode()).hexdigest()[:10]
    new = f"{prefix}_{h}_{ext.lstrip('.')}"
    return new


def find_paired(img_path, lab_dir):
    """找与图片同名的标签文件"""
    base = os.path.splitext(os.path.basename(img_path))[0]
    for ext in (".txt",):
        p = os.path.join(lab_dir, base + ext)
        if os.path.exists(p):
            return p
    return None


def poly_to_box(line):
    """把一行标签转成检测框格式。返回 (cls, cx, cy, w, h) 或 None(空/坏)"""
    v = line.strip().split()
    if len(v) < 5:
        return None
    cls = int(float(v[0]))
    coords = [float(x) for x in v[1:]]
    if len(coords) == 4:  # 已是检测框
        cx, cy, w, h = coords
    else:  # 多边形
        xs = coords[0::2]
        ys = coords[1::2]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = x2 - x1, y2 - y1
    # 边界保护：防止浮点越界
    cx = max(0.0, min(1.0, cx)); cy = max(0.0, min(1.0, cy))
    w = max(0.0, min(1.0, w)); h = max(0.0, min(1.0, h))
    return (cls, cx, cy, w, h)


def copy_set(src_img_dir, src_lab_dir, dst_img_dir, dst_lab_dir, prefix, img_exts=(".jpg", ".png", ".jpeg", ".webp")):
    """复制一套图片+标签到目标，标签统一转检测框。返回 (图片数, 标签数, 空标签数)"""
    os.makedirs(dst_img_dir, exist_ok=True)
    os.makedirs(dst_lab_dir, exist_ok=True)
    n_img = n_lab = n_empty = 0
    for name in sorted(os.listdir(src_img_dir)):
        if not name.lower().endswith(img_exts):
            continue
        base = os.path.splitext(name)[0]
        src_img = os.path.join(src_img_dir, name)
        lab = find_paired(src_img, src_lab_dir)
        new_img_name = shorten_name(prefix, name)
        new_img = os.path.join(dst_img_dir, new_img_name)
        new_lab = os.path.join(dst_lab_dir, os.path.splitext(new_img_name)[0] + ".txt")

        # 复制图片
        shutil.copy2(src_img, new_img)
        n_img += 1

        # 转换标签
        if lab is None:
            # 无标签文件 -> 空标签背景帧
            with open(new_lab, "w") as f:
                f.write("")
            n_empty += 1
            continue

        lines = []
        for line in open(lab, encoding="utf-8"):
            if not line.strip():
                continue
            box = poly_to_box(line)
            if box is not None:
                cls, cx, cy, w, h = box
                lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        if not lines:
            n_empty += 1
        with open(new_lab, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        n_lab += 1
    return n_img, n_lab, n_empty


def main():
    # ---------- 训练集 ----------
    dst_tr = os.path.join(DST, "train")
    # 1) bvn train
    ni, nl, ne = copy_set(
        os.path.join(SRC_BVN, "images", "train"),
        os.path.join(SRC_BVN, "labels", "train"),
        os.path.join(dst_tr, "images"), os.path.join(dst_tr, "labels"), "bvn")
    print(f"bvn train: {ni} 图, {nl} 带标签, {ne} 空标签")

    # 2) v1 train（检测框，直接用）
    ni, nl, ne = copy_set(
        os.path.join(SRC_V1, "train", "images"),
        os.path.join(SRC_V1, "train", "labels"),
        os.path.join(dst_tr, "images"), os.path.join(dst_tr, "labels"), "v1")
    print(f"v1 train: {ni} 图, {nl} 带标签, {ne} 空标签")

    # 3) v5 全新 train（不在 bvn train/val/test 的）
    # 先收集 bvn 所有文件名
    bvn_all = set()
    for split in ("train", "val", "test"):
        for f in os.listdir(os.path.join(SRC_BVN, "images", split)):
            bvn_all.add(os.path.basename(f))
    v5_img_dir = os.path.join(SRC_V5, "train", "images")
    v5_lab_dir = os.path.join(SRC_V5, "train", "labels")
    new_v5 = [f for f in os.listdir(v5_img_dir) if f not in bvn_all]
    print(f"v5 全新图: {len(new_v5)}")

    os.makedirs(os.path.join(dst_tr, "images"), exist_ok=True)
    os.makedirs(os.path.join(dst_tr, "labels"), exist_ok=True)
    n_img = n_lab = n_empty = 0
    for name in sorted(new_v5):
        base = os.path.splitext(name)[0]
        new_img_name = shorten_name("v5", name)
        shutil.copy2(os.path.join(v5_img_dir, name),
                     os.path.join(dst_tr, "images", new_img_name))
        n_img += 1
        new_lab_name = os.path.splitext(new_img_name)[0] + ".txt"
        lab = os.path.join(v5_lab_dir, base + ".txt")
        if os.path.exists(lab):
            lines = []
            for line in open(lab, encoding="utf-8"):
                if not line.strip():
                    continue
                box = poly_to_box(line)
                if box is not None:
                    cls, cx, cy, w, h = box
                    lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            if not lines:
                n_empty += 1
            with open(os.path.join(dst_tr, "labels", new_lab_name), "w", encoding="utf-8", newline="\n") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
            n_lab += 1
        else:
            with open(os.path.join(dst_tr, "labels", new_lab_name), "w") as f:
                f.write("")
            n_empty += 1
    print(f"v5 新 train: {n_img} 图, {n_lab} 带标签, {n_empty} 空标签")

    # ---------- 验证集 ----------
    dst_va = os.path.join(DST, "val")
    ni, nl, ne = copy_set(
        os.path.join(SRC_BVN, "images", "val"),
        os.path.join(SRC_BVN, "labels", "val"),
        os.path.join(dst_va, "images"), os.path.join(dst_va, "labels"), "bvn")
    print(f"bvn val: {ni} 图, {nl} 带标签, {ne} 空标签")

    ni, nl, ne = copy_set(
        os.path.join(SRC_V1, "valid", "images"),
        os.path.join(SRC_V1, "valid", "labels"),
        os.path.join(dst_va, "images"), os.path.join(dst_va, "labels"), "v1")
    print(f"v1 valid: {ni} 图, {nl} 带标签, {ne} 空标签")

    ni, nl, ne = copy_set(
        os.path.join(SRC_V1, "test", "images"),
        os.path.join(SRC_V1, "test", "labels"),
        os.path.join(dst_va, "images"), os.path.join(dst_va, "labels"), "v1t")
    print(f"v1 test: {ni} 图, {nl} 带标签, {ne} 空标签")

    print(f"\n合并完成 -> {DST}")


if __name__ == "__main__":
    main()
