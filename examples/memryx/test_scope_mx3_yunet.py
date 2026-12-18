import unittest

import numpy as np

from scope_mx3_yunet import encode_region, inside, select_detection


class EvidenceTests(unittest.TestCase):
    def test_source_pixels_are_not_stretched_to_square(self):
        image = np.full((360, 640, 3), 179, dtype=np.uint8)
        padded, t = encode_region(image, None)
        self.assertEqual(t, (0, 0, 640, 360, 1.0))
        np.testing.assert_array_equal(padded[:360, :, :], image)
        self.assertFalse(padded[360:, :, :].any())

    def test_large_cropped_roi_maps_to_source_offsets(self):
        image = np.zeros((1000, 1200, 3), dtype=np.uint8)
        _, t = encode_region(image, [40, 80, 900, 450])
        self.assertEqual(t, (40, 80, 900, 450, 640 / 900))
        with self.assertRaises(ValueError):
            encode_region(image, [0, 0, 1201, 400])

    def test_confirmation_rejects_bystanders_and_ambiguous_anchors(self):
        candidates = [{"box_xywh": [0, 0, 50, 50], "score": .999},
                      {"box_xywh": [35, 35, 50, 50], "score": .8}]
        self.assertEqual(select_detection(candidates, [76, 76]), (1, "selected"))
        self.assertEqual(select_detection(candidates, [42, 40]), (None, "ambiguous"))
        self.assertEqual(select_detection(candidates, [100, 100]), (None, "miss"))
        self.assertEqual(select_detection(candidates, None), (None, "unrequested"))
        self.assertFalse(inside([50, 50], [0, 0, 50, 50]))


if __name__ == "__main__":
    unittest.main()
