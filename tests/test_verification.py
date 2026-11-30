"""Edge cases affecting whether an image is counted as a target failure."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import iou
from evaluate import verify

CFG = {"verification_iou": 0.5, "small_height_px": 32}


def gt(identity, box):
    return {"id": identity, "bbox": box}


class VerificationTests(unittest.TestCase):
    def test_single_prediction_cannot_explain_two_people(self):
        result = verify([gt(1, [0, 0, 10, 20]), gt(2, [0, 0, 10, 20])], [{"box": [0, 0, 10, 20]}], CFG)
        self.assertTrue(result["verified"])
        self.assertEqual(len(result["missed_small_gt"]), 1)

    def test_height_boundary_is_strict(self):
        self.assertFalse(verify([gt(1, [0, 0, 10, 32])], [], CFG)["verified"])
        self.assertTrue(verify([gt(1, [0, 0, 10, 31.99])], [], CFG)["verified"])

    def test_image_without_people_is_negative(self):
        self.assertFalse(verify([], [{"box": [0, 0, 10, 20]}], CFG)["verified"])

    def test_iou_boundary_and_detection_outside_person(self):
        annotations = [gt(1, [0, 0, 10, 20])]
        self.assertFalse(verify(annotations, [{"box": [0, 0, 10, 10]}], CFG)["verified"])
        self.assertTrue(verify(annotations, [{"box": [100, 100, 110, 120]}], CFG)["verified"])
        self.assertEqual(iou([0, 0, 0, 0], [0, 0, 0, 0]), 0)


if __name__ == "__main__":
    unittest.main()
