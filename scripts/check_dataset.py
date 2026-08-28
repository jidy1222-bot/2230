from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.gpr_detector.config import load_yaml


def check_split(root: Path, image_rel: str, names: dict[int, str]) -> tuple[int, Counter[int], list[str]]:
    image_dir = root / image_rel
    label_dir = Path(str(image_dir).replace("images", "labels", 1))
    if not image_dir.is_dir():
        return 0, Counter(), [f"图像目录不存在: {image_dir}"]
    if not label_dir.is_dir():
        return 0, Counter(), [f"标签目录不存在: {label_dir}"]
    image_files = [p for p in image_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
    counts: Counter[int] = Counter()
    errors: list[str] = []
    for image in image_files:
        label = label_dir / image.relative_to(image_dir).with_suffix(".txt")
        if not label.is_file():
            errors.append(f"缺少标签: {label}")
            continue
        for line_no, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
            fields = line.split()
            if len(fields) != 5:
                errors.append(f"{label}:{line_no} 应为 5 列")
                continue
            try:
                class_id = int(fields[0])
                coords = [float(value) for value in fields[1:]]
            except ValueError:
                errors.append(f"{label}:{line_no} 含非数字内容")
                continue
            if class_id not in names:
                errors.append(f"{label}:{line_no} 未知类别 {class_id}")
            elif not all(0 <= value <= 1 for value in coords):
                errors.append(f"{label}:{line_no} 坐标未归一化")
            else:
                counts[class_id] += 1
    if not image_files:
        errors.append(f"图像目录为空: {image_dir}")
    return len(image_files), counts, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="检查 GPR YOLO 数据集")
    parser.add_argument("--data", default="configs/gpr_dataset.yaml")
    args = parser.parse_args()
    config = load_yaml(args.data)
    root = PROJECT_ROOT / config["path"]
    names = {int(key): value for key, value in config["names"].items()}
    all_errors: list[str] = []
    for split in ("train", "val", "test"):
        total, counts, errors = check_split(root, config[split], names)
        print(f"{split}: {total} 张图像, {sum(counts.values())} 个目标, 类别统计={dict(counts)}")
        all_errors.extend(errors)
    if all_errors:
        print("\n发现问题:")
        print("\n".join(all_errors[:100]))
        return 1
    print("\n数据集格式检查通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
