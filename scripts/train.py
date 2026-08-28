from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.gpr_detector.config import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 GPR 缺陷检测模型")
    parser.add_argument("--variant", choices=("baseline", "improved"), default="baseline")
    parser.add_argument("--config", default="configs/project.yaml")
    args = parser.parse_args()

    project = load_yaml(PROJECT_ROOT / args.config)
    model_path = project["models"][args.variant]
    if args.variant == "improved" and not (PROJECT_ROOT / model_path).is_file():
        raise FileNotFoundError(
            f"改进模型结构不存在: {model_path}。请先加入 P2+EMA YAML 并完成 Wise-IoU 注册；"
            "脚本不会自动退回 baseline。"
        )

    from ultralytics import YOLO

    train = project["training"]
    model = YOLO(model_path)
    model.train(
        data=str(PROJECT_ROOT / train["data"]),
        epochs=train["epochs"],
        imgsz=train["imgsz"],
        batch=train["batch"],
        device=train["device"],
        workers=train["workers"],
        seed=train["seed"],
        project=str(PROJECT_ROOT / "runs" / "detect"),
        name=args.variant,
    )


if __name__ == "__main__":
    main()

