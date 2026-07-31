"""Single-owner V4L2 camera worker with a latest-frame buffer."""

import threading
import time

import cv2
import numpy as np


class CameraWorker:
    def __init__(self, config):
        self.config = config
        self._capture = None
        self._thread = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._frame = None
        self._frame_id = 0
        self._frame_timestamp = 0.0
        self._healthy = False
        self._last_error = "camera not started"
        self._measured_fps = 0.0
        self._opened_width = 0
        self._opened_height = 0
        self._last_success = 0.0

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="puzzle-camera",
            daemon=True,
        )
        self._thread.start()

    def close(self):
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._release()

    def _release(self):
        capture = self._capture
        self._capture = None
        if capture is not None:
            try:
                capture.release()
            except Exception:
                pass

    def _open(self):
        self._release()
        device = self.config.get("device", "/dev/video0")
        backend = self.config.get("backend", "v4l2").lower()
        api = cv2.CAP_V4L2 if backend == "v4l2" else cv2.CAP_ANY
        capture = cv2.VideoCapture(device, api)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError("cannot open camera {}".format(device))

        fourcc = str(self.config.get("fourcc", "MJPG"))[:4]
        if len(fourcc) == 4:
            capture.set(
                cv2.CAP_PROP_FOURCC,
                cv2.VideoWriter_fourcc(*fourcc),
            )
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.config.get("width", 1280)))
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.config.get("height", 720)))
        capture.set(cv2.CAP_PROP_FPS, float(self.config.get("fps", 30)))
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._capture = capture

        warmup_frames = int(self.config.get("warmup_frames", 12))
        for _ in range(max(warmup_frames, 0)):
            if self._stop_event.is_set():
                break
            capture.grab()
        self._opened_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._opened_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def _rotate(self, frame):
        degrees = int(self.config.get("rotate_degrees", 0)) % 360
        if degrees == 90:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        if degrees == 180:
            return cv2.rotate(frame, cv2.ROTATE_180)
        if degrees == 270:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return frame

    def _transform(self, frame):
        frame = self._rotate(frame)
        if self.config.get("flip_horizontal", False):
            frame = cv2.flip(frame, 1)
        return frame

    def _run(self):
        cv2.setNumThreads(2)
        reconnect_seconds = float(self.config.get("reconnect_seconds", 2.0))
        sample_start = time.monotonic()
        sample_frames = 0
        consecutive_failures = 0

        while not self._stop_event.is_set():
            if self._capture is None:
                try:
                    self._open()
                    self._last_error = ""
                    consecutive_failures = 0
                except Exception as error:
                    self._healthy = False
                    self._last_error = str(error)
                    self._stop_event.wait(reconnect_seconds)
                    continue

            ok, frame = self._capture.read()
            now = time.monotonic()
            if not ok or frame is None or frame.size == 0:
                consecutive_failures += 1
                self._healthy = False
                self._last_error = "camera frame read failed"
                if consecutive_failures >= 8:
                    self._release()
                    self._stop_event.wait(reconnect_seconds)
                else:
                    time.sleep(0.02)
                continue

            consecutive_failures = 0
            frame = self._transform(frame)
            with self._lock:
                self._frame = frame
                self._frame_id += 1
                self._frame_timestamp = now
            self._healthy = True
            self._last_success = now
            sample_frames += 1
            elapsed = now - sample_start
            if elapsed >= 1.0:
                self._measured_fps = sample_frames / max(elapsed, 0.001)
                sample_frames = 0
                sample_start = now

        self._release()
        self._healthy = False

    def get_latest(self, copy=True):
        with self._lock:
            if self._frame is None:
                return None, self._frame_id, self._frame_timestamp
            frame = self._frame.copy() if copy else self._frame
            return frame, self._frame_id, self._frame_timestamp

    def health(self):
        with self._lock:
            frame_timestamp = self._frame_timestamp
            frame_id = self._frame_id
            opened_width = self._opened_width
            opened_height = self._opened_height
            measured_fps = self._measured_fps
        age_ms = (
            int(max(0.0, time.monotonic() - frame_timestamp) * 1000.0)
            if frame_timestamp
            else None
        )
        stale_after_ms = int(
            float(self.config.get("stale_frame_seconds", 1.5)) * 1000.0
        )
        connected = bool(
            self._healthy
            and age_ms is not None
            and age_ms <= stale_after_ms
        )
        error = self._last_error
        if self._healthy and not connected and age_ms is not None:
            error = "camera frame is stale"
        return {
            "connected": connected,
            "device": self.config.get("device", "/dev/video0"),
            "backend": self.config.get("backend", "v4l2"),
            "width": opened_width,
            "height": opened_height,
            "fps": round(float(measured_fps), 1),
            "frame_id": int(frame_id),
            "frame_age_ms": age_ms,
            "error": error,
        }

    def placeholder(self):
        width = int(self.config.get("preview_width", 960))
        height = int(self.config.get("preview_height", 540))
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:] = (14, 17, 18)
        cv2.rectangle(frame, (24, 24), (width - 24, height - 24), (55, 66, 66), 1)
        cv2.putText(
            frame,
            "CAMERA OFFLINE",
            (46, height // 2 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (65, 176, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            self._last_error[:80],
            (48, height // 2 + 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (150, 158, 158),
            1,
            cv2.LINE_AA,
        )
        return frame
