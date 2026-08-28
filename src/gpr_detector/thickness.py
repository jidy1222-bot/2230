from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Measurement:
    value_m: float
    design_m: float | None
    status: str


class ThicknessCalculator:
    """Convert vertical B-scan separation into physical depth.

    The electromagnetic wave travels to the reflector and back, hence division
    by two in the time-depth equation.
    """

    def __init__(self, image_height_px: int, time_window_ns: float, velocity_m_per_ns: float):
        if image_height_px <= 0:
            raise ValueError("image_height_px 必须大于 0")
        if time_window_ns <= 0 or velocity_m_per_ns <= 0:
            raise ValueError("时窗和传播速度必须大于 0")
        self.image_height_px = image_height_px
        self.time_window_ns = time_window_ns
        self.velocity_m_per_ns = velocity_m_per_ns

    @property
    def metres_per_pixel(self) -> float:
        return self.time_window_ns * self.velocity_m_per_ns / (2 * self.image_height_px)

    def separation_m(self, upper_y_px: float, lower_y_px: float) -> float:
        if not 0 <= upper_y_px <= self.image_height_px:
            raise ValueError("upper_y_px 超出图像范围")
        if not 0 <= lower_y_px <= self.image_height_px:
            raise ValueError("lower_y_px 超出图像范围")
        if lower_y_px < upper_y_px:
            raise ValueError("下界面应位于上界面下方")
        return (lower_y_px - upper_y_px) * self.metres_per_pixel

    def evaluate(self, upper_y_px: float, lower_y_px: float, design_m: float | None) -> Measurement:
        value = self.separation_m(upper_y_px, lower_y_px)
        if design_m is None:
            return Measurement(value, None, "unverified")
        if design_m <= 0:
            raise ValueError("design_m 必须大于 0")
        return Measurement(value, design_m, "insufficient" if value < design_m else "pass")

