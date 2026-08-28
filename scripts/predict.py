from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.gpr_detector.pipeline import GPRDetector


def main() -> None:
    parser = argparse.ArgumentParser(description="单张或批量 GPR B-scan 推理")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--output", default="runs/predictions.csv")
    args = parser.parse_args()

    detector = GPRDetector(args.weights)
    rows = detector.rows(detector.predict(args.source, conf=args.conf))
    output = PROJECT_ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as file:
        fieldnames = ["source", "class_id", "class_name", "confidence", "xyxy"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"完成: {len(rows)} 个目标，结果保存至 {output}")


if __name__ == "__main__":
    main()

