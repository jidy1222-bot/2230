from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class Detection:
    source: str
    class_id: int
    class_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GPRDetector:
    """Thin adapter around Ultralytics so the rest of the project is model-agnostic."""

    def __init__(self, weights: str | Path):
        from ultralytics import YOLO

        self.weights = str(weights)
        self.model = YOLO(self.weights)

    def predict(self, source: str | Path, conf: float = 0.25, iou: float = 0.7) -> list[Detection]:
        results = self.model.predict(source=str(source), conf=conf, iou=iou, verbose=False)
        output: list[Detection] = []
        for result in results:
            names = result.names
            for box in result.boxes:
                class_id = int(box.cls.item())
                output.append(
                    Detection(
                        source=str(result.path),
                        class_id=class_id,
                        class_name=str(names[class_id]),
                        confidence=float(box.conf.item()),
                        xyxy=tuple(float(value) for value in box.xyxy[0].tolist()),
                    )
                )
        return output

    @staticmethod
    def rows(detections: Iterable[Detection]) -> list[dict[str, Any]]:
        return [item.to_dict() for item in detections]

