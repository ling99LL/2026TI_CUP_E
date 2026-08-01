import collections
import os
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
import yaml

from puzzle.controller import PuzzleController
from puzzle.web import create_web_app


class FakeCamera:
    def health(self):
        return {
            "connected": True,
            "device": "/dev/video0",
            "backend": "v4l2",
            "width": 1280,
            "height": 720,
            "fps": 30.0,
            "frame_id": 100,
            "frame_age_ms": 5,
            "error": "",
        }


class StrictNoMotion:
    def __init__(self):
        self.calls = []

    def status(self):
        return {
            "connected": False,
            "mode": "serial",
            "stm32": "DISCONNECTED",
            "active_plan_id": None,
            "current_step": 0,
            "current_x": 0.0,
            "current_y": 0.0,
            "origin_x": 0.0,
            "origin_y": 0.0,
            "last_rx_age_ms": None,
            "limits": "SAFE",
            "error": "",
        }

    def _forbidden(self, name):
        self.calls.append(name)
        raise AssertionError("preview touched motion method {}".format(name))

    def prepare(self):
        self._forbidden("prepare")

    def execute(self, *args, **kwargs):
        self._forbidden("execute")

    def abort(self, *args, **kwargs):
        self._forbidden("abort")

    def _send(self, *args, **kwargs):
        self._forbidden("_send")


class PlanPreviewTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "config.yaml",
        )
        with open(config_path, "r", encoding="utf-8") as handle:
            self.config = yaml.safe_load(handle)
        self.config["system"]["data_dir"] = self.temporary.name
        self.config["motion"]["mode"] = "serial"
        self.controller = PuzzleController(self.config)
        self.controller.state = "WAIT_START"
        self.controller.camera = FakeCamera()
        self.controller.motion = StrictNoMotion()
        self.controller.vision.manual_paper_quad = np.zeros((4, 2), dtype=np.float32)
        self.controller.vision.manual_paper_valid = True
        self.controller.preview_samples = collections.deque(
            maxlen=self.controller.preview_required_samples
        )
        for frame_id in range(self.controller.preview_required_samples):
            self.controller.preview_samples.append(
                {
                    "frame": np.zeros((32, 48, 3), dtype=np.uint8),
                    "paper": {"id": "paper"},
                    "regions": {"id": "regions"},
                    "detections": [{"id": index} for index in range(4)],
                    "frame_id": frame_id + 1,
                }
            )
        self.controller.preview_status = "ready_to_plan"

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def make_fused():
        return {
            "paper": {"id": "paper"},
            "regions": {"id": "regions"},
            "detections": [{"id": index} for index in range(4)],
        }

    @staticmethod
    def make_plan():
        pieces = []
        steps = []
        for index in range(4):
            piece_id = index + 1
            pieces.append(
                {
                    "piece_index": index,
                    "piece_id": piece_id,
                    "order": piece_id,
                    "source_center_mm": (20.0 + index * 10.0, 30.0),
                }
            )
            steps.append(
                {
                    "order": piece_id,
                    "piece_id": piece_id,
                    "source_mm": [20.0 + index * 10.0, 30.0],
                    "target_mm": [180.0 + index * 5.0, 80.0],
                    "source_px": [20 + index * 10, 30],
                    "target_px": [180 + index * 5, 80],
                    "target_points_px": [[175, 75], [185, 75], [185, 85]],
                    "rotation_degrees": 90.0,
                    "distance_mm": 150.0,
                    "shape_score": 0.1,
                }
            )
        return {
            "mode": "fixed",
            "score": 0.2,
            "geometry_score": 0.2,
            "texture_score": 0.0,
            "fill_gap": 0.0,
            "long_side_mm": 100.0,
            "short_side_mm": 60.0,
            "confidence": 0.8,
            "candidate_count": 1,
            "nodes": 1,
            "elapsed_ms": 20,
            "pieces": pieces,
            "steps": steps,
        }

    def run_preview(self):
        with mock.patch.object(
            self.controller.vision,
            "fuse_stable_results",
            return_value=self.make_fused(),
        ) as fusion, mock.patch.object(
            self.controller.vision,
            "plan",
            return_value=self.make_plan(),
        ) as planner:
            ok, message, preview_id = self.controller.request_plan_preview("fixed")
            self.assertTrue(ok, message)
            self.assertIsNotNone(preview_id)
            self.controller.preview_thread.join(timeout=2.0)
            self.assertFalse(self.controller.preview_thread.is_alive())
            fusion.assert_called_once()
            planner.assert_called_once()
        return preview_id

    def test_preview_never_touches_motion_and_stays_idle(self):
        preview_id = self.run_preview()
        self.assertEqual(self.controller.motion.calls, [])
        self.assertEqual(self.controller.state, "WAIT_START")
        self.assertIsNone(self.controller.plan)
        self.assertIsNone(self.controller.run_id)
        self.assertIsNone(self.controller.run_started_at)
        self.assertEqual(self.controller.current_step, 0)
        self.assertEqual(self.controller.preview_status, "ready")
        self.assertEqual(self.controller.preview_id, preview_id)

        status = self.controller.status()
        self.assertFalse(status["running"])
        self.assertEqual(status["steps_total"], 0)
        self.assertEqual(status["plan_source"], "preview")
        self.assertEqual(status["plan"]["kind"], "preview")
        self.assertEqual(len(status["plan"]["steps"]), 4)
        self.assertTrue(status["preview"]["no_serial_tx"])
        self.assertTrue(status["controls"]["can_preview"])
        self.assertFalse(status["controls"]["can_start"])

    def test_preview_requires_full_fusion_window(self):
        self.controller.preview_samples.pop()
        ok, message, preview_id = self.controller.request_plan_preview("fixed")
        self.assertFalse(ok)
        self.assertIsNone(preview_id)
        self.assertIn("9/10", message)
        self.assertIsNone(self.controller.preview_plan)
        self.assertEqual(self.controller.motion.calls, [])

    def test_clear_preview_does_not_send_stop(self):
        self.run_preview()
        ok, message = self.controller.clear_plan_preview()
        self.assertTrue(ok, message)
        self.assertIsNone(self.controller.preview_plan)
        self.assertNotEqual(self.controller.preview_status, "planning")
        self.assertEqual(self.controller.motion.calls, [])
        self.assertIsNone(self.controller.status()["plan"])

    def test_mode_change_invalidates_preview_without_motion(self):
        self.run_preview()
        ok, message = self.controller.set_mode("geometry")
        self.assertTrue(ok, message)
        self.assertIsNone(self.controller.preview_plan)
        self.assertEqual(len(self.controller.preview_samples), 0)
        self.assertEqual(self.controller.motion.calls, [])

    def test_preview_api_is_separate_from_run_and_abort(self):
        application = create_web_app(self.controller, self.config)
        client = application.test_client()
        with mock.patch.object(
            self.controller.vision,
            "fuse_stable_results",
            return_value=self.make_fused(),
        ), mock.patch.object(
            self.controller.vision,
            "plan",
            return_value=self.make_plan(),
        ), mock.patch.object(
            self.controller,
            "start_run",
            side_effect=AssertionError("run API called"),
        ), mock.patch.object(
            self.controller,
            "abort_run",
            side_effect=AssertionError("abort API called"),
        ):
            response = client.post(
                "/api/v1/plans/preview",
                json={"mode": "fixed"},
            )
            self.assertEqual(response.status_code, 202)
            self.controller.preview_thread.join(timeout=2.0)
            response = client.post(
                "/api/v1/plans/preview/clear",
                json={},
            )
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.get_json()["no_serial_tx"])
        self.assertEqual(self.controller.motion.calls, [])

    def test_time_limit_warn_only_keeps_execution_running_and_warns_once(self):
        self.controller.config["system"]["time_limit_action"] = "warn_only"
        self.controller.state = "EXECUTE"
        self.controller.run_started_at = time.monotonic() - 121.0
        self.controller.run_finished_at = None

        self.controller._enforce_safety_limits()
        self.controller._enforce_safety_limits()

        self.assertEqual(self.controller.state, "EXECUTE")
        self.assertFalse(self.controller.run_abort_event.is_set())
        self.assertIsNone(self.controller.run_finished_at)
        self.assertEqual(self.controller.motion.calls, [])
        warnings = [
            event
            for event in self.controller.events
            if "任务继续执行" in event["message"]
        ]
        self.assertEqual(len(warnings), 1)
        status = self.controller.status()
        self.assertTrue(status["time_limit_exceeded"])
        self.assertEqual(status["remaining_seconds"], 0.0)
        self.assertGreaterEqual(status["overtime_seconds"], 1.0)

    def test_camera_loss_still_stops_after_time_limit(self):
        self.controller.config["system"]["time_limit_action"] = "warn_only"
        self.controller.state = "EXECUTE"
        self.controller.run_started_at = time.monotonic() - 121.0
        abort_reasons = []
        self.controller.motion.abort = abort_reasons.append
        self.controller.camera.health = lambda: {"connected": False}

        self.controller._enforce_safety_limits()

        self.assertEqual(abort_reasons, ["CAMERA_LOST"])
        self.assertTrue(self.controller.run_abort_event.is_set())
        self.assertEqual(self.controller.state, "SAFE_STOP")
        self.assertEqual(self.controller.current_phase, "CAMERA_LOST")


if __name__ == "__main__":
    unittest.main()
