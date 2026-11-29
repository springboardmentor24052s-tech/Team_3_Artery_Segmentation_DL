import unittest

import numpy as np

from app.vessel_analysis import analyze_vessel_mask


class VesselAnalysisTests(unittest.TestCase):
    def test_extracts_centerline_and_pixel_widths_from_vessel_mask(self):
        mask = np.zeros((32, 48), dtype=np.uint8)
        mask[12:20, 6:42] = 255

        result, centerline, width_map = analyze_vessel_mask(mask)

        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["measurement_available"])
        self.assertGreater(result["centerline_pixels"], 0)
        self.assertGreater(result["minimum_width_px"], 0)
        self.assertEqual(centerline.shape, mask.shape)
        self.assertEqual(width_map.shape, (32, 48, 3))

    def test_empty_mask_reports_unavailable_measurements(self):
        mask = np.zeros((16, 16), dtype=np.uint8)

        result, centerline, width_map = analyze_vessel_mask(mask)

        self.assertEqual(result["status"], "unavailable")
        self.assertFalse(result["measurement_available"])
        self.assertEqual(result["centerline_pixels"], 0)
        self.assertIsNone(result["minimum_width_px"])
        self.assertFalse(centerline.any())
        self.assertFalse(width_map.any())

    def test_rejects_non_grayscale_masks(self):
        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            analyze_vessel_mask(np.zeros((8, 8, 3), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
