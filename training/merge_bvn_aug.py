"""合并单类别 YOLO 数据集，同时记录原图来源、缺标、重复及标注冲突。"""
import argparse
import csv
import hashlib
import math
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
PRIORITY = ("test", "val", "train")


def poly_to_box(line):
    """输入 YOLO 矩形或多边形，裁至图像边界后转为归一化矩形。"""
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
    if round(x2 - x1, 8) <= 0 or round(y2 - y1, 8) <= 0:
        raise ValueError("标注框无有效面积")
    return f"0 {(x1+x2)/2:.8f} {(y1+y2)/2:.8f} {x2-x1:.8f} {y2-y1:.8f}"


def pairs(root, split):
    for name in (("val", "valid") if split == "val" else (split,)):
        for images, labels in [(root / name / "images", root / name / "labels"),
                               (root / "images" / name, root / "labels" / name)]:
            if images.is_dir():
                for img in sorted(images.iterdir()):
                    if img.is_file() and img.suffix.lower() in EXTENSIONS:
                        yield img, labels / (img.stem + ".txt")


def read_boxes(label):
    if not label.is_file():
        return None
    boxes = []
    for num, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
        if line.strip():
            try:
                boxes.append(poly_to_box(line))
            except ValueError as exc:
                raise ValueError(f"{label} 第 {num} 行，{exc}") from exc
    return tuple(sorted(set(boxes)))  # 明确的空标签是背景，不能与缺少文件混用。


@dataclass
class Sample:
    split: str
    image: Path
    boxes: tuple[str, ...] | None


def scan(sources):
    selected, issues = {}, []
    for split in PRIORITY:
        for source in sources:
            for image, label in pairs(source, split):
                with image.open("rb") as stream:
                    key = hashlib.file_digest(stream, "sha256").hexdigest()
                boxes = read_boxes(label)
                previous = selected.get(key)
                if boxes is None:
                    issues.append(("缺少标签", split, image, "", label))
                if previous is None:
                    selected[key] = Sample(split, image, boxes)
                elif previous.boxes is None and previous.split == split and boxes is not None:
                    # 同一子集允许以有标注的副本补齐缺标。不同子集仍锁定高优先级。
                    selected[key] = Sample(split, image, boxes)
                elif boxes is not None:
                    if previous.boxes is None:
                        reason = "高优先级副本缺标，暂不收录"
                    elif previous.boxes != boxes:
                        reason = "同图标注冲突"
                    else:
                        reason = "重复图片"
                    issues.append((reason, split, image, previous.split, previous.image))
    return {k: s for k, s in selected.items() if s.boxes is not None}, issues


def export(samples, issues, out, audit_only=False):
    counts = Counter(sample.split for sample in samples.values())
    if not audit_only and (not counts["train"] or not counts["val"]):
        raise ValueError(f"需要有效训练与验证样本，当前计数 {dict(counts)}。可用 --audit-only 排查。")
    out.mkdir(parents=True, exist_ok=False)
    with (out / "issues.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(("问题", "所在子集", "原图路径", "优先子集", "对照图或应有标签路径"))
        table.writerows(issues)
    with (out / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(("sha256", "split", "source", "boxes"))
        for key, sample in samples.items():
            table.writerow((key, sample.split, sample.image, len(sample.boxes)))
    if audit_only:
        return counts
    for split in counts:
        for name in ("images", "labels"):
            (out / split / name).mkdir(parents=True)
    for digest, sample in samples.items():
        root = out / sample.split
        stem = digest[:24]
        shutil.copyfile(sample.image, root / "images" / (stem + sample.image.suffix.lower()))
        (root / "labels" / (stem + ".txt")).write_text(
            "".join(s + "\n" for s in sample.boxes), encoding="utf-8")
    lines = [f"{s}: {s}/images" for s in ("train", "val", "test") if counts[s]]
    lines.append("names: [rockfall]")
    (out / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", nargs="+", type=Path, help="一个或多个 YOLO 数据集根目录")
    p.add_argument("--out", required=True, type=Path, help="新的输出目录")
    p.add_argument("--audit-only", action="store_true", help="只生成清单与问题表，不复制训练数据")
    args = p.parse_args()
    sources = [root.resolve() for root in args.sources]
    for root in sources:
        if not root.is_dir():
            p.error(f"数据目录不存在：{root}")
    if args.out.exists():
        p.error("请选择尚不存在的输出目录，避免混入旧数据")
    try:
        samples, issues = scan(sources)
        if not samples and not issues:
            p.error("没有找到图片，请检查数据集布局")
        counts = export(samples, issues, args.out.resolve(), args.audit_only)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    print(f"可用样本 {dict(counts)}，问题统计 {dict(Counter(i[0] for i in issues))}")
    print(f"请核对 {args.out / 'issues.csv'}，尤其是同图标注冲突。")


if __name__ == "__main__":
    main()
