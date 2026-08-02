import os
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np
import yaml

from puzzle.controller import PuzzleController


class FakeCamera:
    def __init__(self, frame):
        self.frame = frame

    def get_latest(self, copy=True):
        frame = self.frame.copy() if copy else self.frame
        return frame, 1, 0.0

    def health(self):
        return {"connected": True}


class PaperCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "config.yaml",
        )
        with open(config_path, "r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        config["system"]["data_dir"] = self.temporary.name
        config["motion"]["mode"] = "simulation"
        self.controller = PuzzleController(config)
        self.controller.state = "WAIT_START"
        self.frame = np.full((315, 560, 3), 235, dtype=np.uint8)
        cv2.rectangle(
            self.frame,
            (82, 17),
            (478, 297),
            (35, 35, 35),
            -1,
        )
        self.corners = [[82, 17], [478, 17], [478, 297], [82, 297]]
        self.controller.camera = FakeCamera(self.frame)

    def tearDown(self):
        self.temporary.cleanup()

    def test_save_is_atomic_and_clear_removes_persisted_quad(self):
        ok, message = self.controller.set_paper_corners(self.corners)
        self.assertTrue(ok, message)
        path = self.controller._paper_calibration_path()
        self.assertTrue(os.path.isfile(path))
        saved = np.load(path, allow_pickle=False)
        self.assertTrue(np.allclose(saved, self.corners))
        self.assertTrue(self.controller.vision.manual_paper_valid)

        ok, message = self.controller.clear_paper_corners()
        self.assertTrue(ok, message)
        self.assertFalse(os.path.exists(path))
        self.assertIsNone(self.controller.vision.manual_paper_quad)

    def test_save_failure_does_not_change_current_calibration(self):
        previous = np.asarray(
            [[84, 19], [476, 19], [476, 295], [84, 295]],
            dtype=np.float32,
        )
        self.controller.vision.manual_paper_quad = previous.copy()
        self.controller.vision.manual_paper_valid = True
        with mock.patch.object(
            self.controller,
            "_atomic_save_quad",
            side_effect=OSError("read-only target"),
        ):
            ok, _ = self.controller.set_paper_corners(self.corners)
        self.assertFalse(ok)
        self.assertTrue(
            np.array_equal(self.controller.vision.manual_paper_quad, previous)
        )
        self.assertTrue(self.controller.vision.manual_paper_valid)

    def test_clear_failure_does_not_change_current_calibration(self):
        ok, message = self.controller.set_paper_corners(self.corners)
        self.assertTrue(ok, message)
        previous = self.controller.vision.manual_paper_quad.copy()
        with mock.patch("puzzle.controller.os.remove", side_effect=OSError("busy")):
            ok, _ = self.controller.clear_paper_corners()
        self.assertFalse(ok)
        self.assertTrue(
            np.array_equal(self.controller.vision.manual_paper_quad, previous)
        )
        self.assertTrue(self.controller.vision.manual_paper_valid)

    def test_active_task_rejects_set_and_clear(self):
        previous = np.asarray(self.corners, dtype=np.float32)
        self.controller.vision.manual_paper_quad = previous.copy()
        self.controller.vision.manual_paper_valid = True
        self.controller.state = "PLAN"
        ok, _ = self.controller.set_paper_corners(self.corners)
        self.assertFalse(ok)
        ok, _ = self.controller.clear_paper_corners()
        self.assertFalse(ok)
        self.assertTrue(
            np.array_equal(self.controller.vision.manual_paper_quad, previous)
        )

    def test_manual_calibration_is_required_and_never_auto_detected(self):
        self.controller.vision.manual_paper_quad = None
        self.controller.vision.manual_paper_valid = False
        result = self.controller.vision.process(
            self.frame,
            "fixed",
            "WAIT_START",
        )
        self.assertIsNone(result["paper"])

        ok, message, run_id = self.controller.start_run()
        self.assertFalse(ok)
        self.assertIsNone(run_id)
        self.assertIn("手动标定", message)


if __name__ == "__main__":
    unittest.main()
