"""合并单类别落石数据，保留验证集与测试集隔离，输出标准 YOLO 检测框。"""
import argparse
import hashlib
import math
import shutil
from pathlib import Path

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def poly_to_box(line):
    """输入为 YOLO 框或多边形，输出为类别 0 的归一化矩形框。"""
    cls, *coords = map(float, line.split())
    if cls != 0 or len(coords) < 4 or len(coords) % 2 or not all(map(math.isfinite, coords)):
        raise ValueError("类别必须为 0，且坐标成对、有限")
    if len(coords) == 4:
        cx, cy, w, h = coords
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    else:
        xs, ys = coords[::2], coords[1::2]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(1, x2), min(1, y2)
    if x1 >= x2 or y1 >= y2:
        raise ValueError("标注框无有效面积")
    return f"0 {(x1+x2)/2:.8f} {(y1+y2)/2:.8f} {x2-x1:.8f} {y2-y1:.8f}"


def pairs(root, split):
    for name in (["val", "valid"] if split == "val" else [split]):
        for images, labels in [(root / name / "images", root / name / "labels"),
                               (root / "images" / name, root / "labels" / name)]:
            if images.is_dir():
                for img in sorted(images.iterdir()):
                    if img.is_file() and img.suffix.lower() in EXTENSIONS:
                        yield img, labels / (img.stem + ".txt")
                return


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", nargs="+", type=Path, help="一个或多个 YOLO 数据集根目录")
    p.add_argument("--out", required=True, type=Path, help="新的输出目录")
    args = p.parse_args()
    out = args.out.resolve()
    for source in args.sources:
        if not source.is_dir():
            p.error(f"数据目录不存在：{source}")
    if out.exists():
        p.error("请选择尚不存在的输出目录，避免混入旧数据")
    seen, pending = set(), []
    counts = dict(test=0, val=0, train=0)
    duplicate = missing = 0
    # 先保留测试和验证样本，避免同一张图进入训练集。
    for split in counts:
        for source in args.sources:
            for img, label in pairs(source, split):
                key = hashlib.sha256(img.read_bytes()).hexdigest()
                if key in seen:
                    duplicate += 1
                    continue
                seen.add(key)
                if not label.is_file():
                    missing += 1
                    continue  # 明确为空的标签可以训练，缺失标签则不能假定是背景。
                lines = label.read_text(encoding="utf-8-sig").splitlines()
                try:
                    boxes = [poly_to_box(s) for s in lines if s.strip()]
                except ValueError as exc:
                    p.error(f"{label}：{exc}")
                pending.append((split, img, key[:24], boxes))
                counts[split] += 1
    if not counts["train"] or not counts["val"]:
        p.error(f"需要有效训练和验证样本，当前计数 {counts}，缺标签 {missing} 张")
    out.mkdir(parents=True)
    for split in counts:
        if counts[split]:
            for name in ("images", "labels"):
                (out / split / name).mkdir(parents=True)
    for split, img, stem, boxes in pending:
        shutil.copyfile(img, out / split / "images" / (stem + img.suffix.lower()))
        (out / split / "labels" / (stem + ".txt")).write_text(
            "".join(s + "\n" for s in boxes), encoding="utf-8")
    # 未指定 path 时，Ultralytics 以该 YAML 所在目录解析各子目录。
    lines = [f"{s}: {s}/images" for s in ("train", "val", "test") if counts[s]]
    lines.append("names: [rockfall]")
    (out / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"输出 {out}，各集合 {counts}，去重 {duplicate} 张，跳过缺标签 {missing} 张。")


if __name__ == "__main__":
    main()
