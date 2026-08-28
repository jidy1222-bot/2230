import unittest

from src.gpr_detector.thickness import ThicknessCalculator


class ThicknessCalculatorTest(unittest.TestCase):
    def test_depth_conversion_and_evaluation(self) -> None:
        calculator = ThicknessCalculator(image_height_px=500, time_window_ns=20, velocity_m_per_ns=0.1)
        self.assertAlmostEqual(calculator.metres_per_pixel, 0.002)
        self.assertAlmostEqual(calculator.separation_m(100, 300), 0.4)
        self.assertEqual(calculator.evaluate(100, 300, 0.45).status, "insufficient")
        self.assertEqual(calculator.evaluate(100, 300, 0.35).status, "pass")
        self.assertEqual(calculator.evaluate(100, 300, None).status, "unverified")


if __name__ == "__main__":
    unittest.main()
