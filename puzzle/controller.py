"""Bounded-thread orchestrator and competition state machine."""

import collections
import datetime
import json
import math
import os
import platform
import shutil
import tempfile
import threading
import time
import traceback

import cv2
import numpy as np

from .audio import CompletionSound
from .camera import CameraWorker
from .motion import MotionLink
from .vision import VisionPipeline


STATE_LABELS = {
    "BOOT": "系统启动",
    "WAIT_CAMERA": "等待摄像头",
    "WAIT_START": "等待开始",
    "EXPOSURE_SETTLE": "曝光稳定",
    "CAPTURE_BURST": "连续采样",
    "DETECT_STABLE": "碎片稳定检测",
    "PLAN": "全局规划",
    "EXECUTE": "执行搬运",
    "FINAL_VERIFY": "最终复检",
    "DONE": "任务完成",
    "SAFE_STOP": "安全停止",
    "ERROR": "系统故障",
}

MODE_METADATA = {
    "fixed": {
        "id": "fixed",
        "number": "01",
        "title": "固定四片",
        "subtitle": "100 × 60 mm",
        "description": "识别自备四片模板，直接搬运到最终矩形位置。",
        "expected": "固定 4 片",
        "score": "50 分",
    },
    "geometry": {
        "id": "geometry",
        "number": "02",
        "title": "未知纯白",
        "subtitle": "动态 1–4 片",
        "description": "按边长、角度与矩形约束执行全局几何搜索。",
        "expected": "1–4 片",
        "score": "20 分",
    },
    "texture": {
        "id": "texture",
        "number": "03",
        "title": "扑克牌纹理",
        "subtitle": "几何 + 花纹",
        "description": "在几何候选上增加 Lab、梯度与红黑纹理连续性评分。",
        "expected": "1–4 片",
        "score": "30 分",
    },
}

ACTIVE_STATES = {
    "EXPOSURE_SETTLE",
    "CAPTURE_BURST",
    "DETECT_STABLE",
    "PLAN",
    "EXECUTE",
    "FINAL_VERIFY",
}


class PuzzleController:
    def __init__(self, config):
        self.config = config
        self.lock = threading.RLock()
        self.vision_lock = threading.RLock()
        self.stop_event = threading.Event()
        self.run_abort_event = threading.Event()
        self.camera = CameraWorker(config["camera"])
        self.vision = VisionPipeline(config)
        self.motion = MotionLink(config["motion"], self.add_event)
        self.thread = None
        self.watchdog_thread = None
        self.execution_thread = None
        self.state = "BOOT"
        self.state_changed_at = time.monotonic()
        self.mode = config["system"].get("default_mode", "fixed")
        if self.mode not in MODE_METADATA:
            self.mode = "fixed"
        self.run_id = None
        self.run_started_at = None
        self.run_finished_at = None
        self.current_phase = "IDLE"
        self.current_step = 0
        self.plan = None
        self.planning_snapshot = None
        self.plan_error = ""
        self.plan_attempts = 0
        self.last_plan_attempt = 0.0
        self.preview_generation = 0
        self.preview_plan = None
        self.preview_status = "collecting"
        self.preview_error = ""
        self.preview_mode = self.mode
        self.preview_id = None
        self.preview_started_at = 0.0
        self.preview_generated_at = 0.0
        self.preview_source_frame_id = None
        self.preview_invalid_frames = 0
        self.preview_thread = None
        self.capture_burst_count = 0
        self.preview_required_samples = max(
            3,
            int(
                config.get("verification", {}).get(
                    "fusion_frames",
                    10,
                )
            ),
        )
        self.preview_samples = collections.deque(
            maxlen=self.preview_required_samples,
        )
        self.stable_samples = collections.deque(
            maxlen=max(
                3,
                int(
                    config.get("verification", {}).get(
                        "fusion_frames",
                        10,
                    )
                ),
            )
        )
        self.final_verify_started = 0.0
        self.verification_report = None
        self.time_limit_warning_emitted = False
        self.result_message = "选择任务后开始"
        self.latest_result = None
        self.latest_frame = None
        self.last_processed_frame_id = -1
        self.last_status_update = time.monotonic()
        self.events = collections.deque(maxlen=240)
        self.event_id = 0
        self.completion_sound = CompletionSound(
            config.get("audio", {}),
            self.add_event,
        )
        self.jpeg_condition = threading.Condition()
        self.jpeg_bytes = None
        self.jpeg_version = 0
        self.jpeg_timestamp = 0.0
        self.snapshot_bytes = None
        self.last_preview_encode = 0.0
        self.last_idempotency_key = None
        self.start_inhibit_until = 0.0
        self.run_directory = None
        self.system_metrics = {
            "temperature_c": None,
            "disk_free_gb": None,
            "memory_note": "Jetson Nano 4GB",
        }
        self.last_metrics_read = 0.0

    def start(self):
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.camera.start()
        self.motion.start()
        self._load_manual_calibration()
        self.thread = threading.Thread(
            target=self._loop,
            name="puzzle-orchestrator",
            daemon=True,
        )
        self.thread.start()
        self.watchdog_thread = threading.Thread(
            target=self._watchdog_loop,
            name="puzzle-safety-watchdog",
            daemon=True,
        )
        self.watchdog_thread.start()
        self.add_event("info", "拼图系统已启动", {"mode": self.mode})

    def close(self):
        self.stop_event.set()
        self.run_abort_event.set()
        with self.lock:
            self.preview_generation += 1
        self.motion.close()
        self.camera.close()
        if self.watchdog_thread and self.watchdog_thread.is_alive():
            self.watchdog_thread.join(timeout=2.0)
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=3.0)
        if self.execution_thread and self.execution_thread.is_alive():
            self.execution_thread.join(timeout=2.0)

    def _set_state(self, state, message=None):
        with self.lock:
            if state == self.state:
                if message:
                    self.result_message = message
                return
            previous = self.state
            self.state = state
            self.state_changed_at = time.monotonic()
            if message:
                self.result_message = message
            self.add_event(
                "info" if state not in ("ERROR", "SAFE_STOP") else "warning",
                "{} → {}".format(
                    STATE_LABELS.get(previous, previous),
                    STATE_LABELS.get(state, state),
                ),
                {"from": previous, "to": state, "message": message or ""},
            )

    def add_event(self, level, message, details=None):
        with self.lock:
            self.event_id += 1
            event = {
                "id": self.event_id,
                "time": datetime.datetime.now().strftime("%H:%M:%S"),
                "timestamp": time.time(),
                "level": level,
                "message": message,
                "details": details or {},
                "state": self.state,
                "run_id": self.run_id,
            }
            self.events.append(event)
            if self.run_directory:
                try:
                    path = os.path.join(self.run_directory, "events.jsonl")
                    with open(path, "a", encoding="utf-8") as handle:
                        handle.write(
                            json.dumps(
                                event,
                                ensure_ascii=False,
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
                except Exception:
                    pass
            return event

    def _make_run_directory(self):
        data_dir = self.config["system"]["data_dir"]
        directory = os.path.join(data_dir, "runs", self.run_id)
        os.makedirs(directory, exist_ok=True)
        self.run_directory = directory
        return directory

    def _save_frame(self, name, frame):
        if self.run_directory and frame is not None:
            try:
                cv2.imwrite(os.path.join(self.run_directory, name), frame)
            except Exception:
                pass

    def set_mode(self, mode):
        if mode not in MODE_METADATA:
            return False, "未知任务模式"
        with self.lock:
            if self.state not in (
                "BOOT",
                "WAIT_CAMERA",
                "WAIT_START",
                "DONE",
                "SAFE_STOP",
                "ERROR",
            ):
                return False, "任务运行中不能切换模式"
            if self.preview_status == "planning":
                return False, "规划预览生成中，请稍候"
            self.mode = mode
            self.plan = None
            self.planning_snapshot = None
            self.plan_error = ""
            self._clear_plan_preview_locked(clear_samples=True)
            self.preview_mode = mode
            self.preview_status = "collecting"
            self.vision.last_plan = None
            self.vision.last_plan_mode = None
            self.vision.reset_stability()
            self.stable_samples.clear()
            self.verification_report = None
            self.current_step = 0
            self.current_phase = "IDLE"
            self.result_message = "已选择：{}".format(MODE_METADATA[mode]["title"])
            self.add_event("info", "切换任务模式", {"mode": mode})
            return True, self.result_message

    def _clear_plan_preview_locked(self, clear_samples=False):
        self.preview_generation += 1
        self.preview_plan = None
        self.preview_error = ""
        self.preview_id = None
        self.preview_started_at = 0.0
        self.preview_generated_at = 0.0
        self.preview_source_frame_id = None
        self.preview_invalid_frames = 0
        if clear_samples:
            self.preview_samples.clear()
        self.preview_status = (
            "ready_to_plan"
            if len(self.preview_samples) >= self.preview_required_samples
            else "collecting"
        )

    @staticmethod
    def _preview_count_valid(mode, detections):
        if mode == "fixed":
            return len(detections) == 4
        return 1 <= len(detections) <= 4

    @staticmethod
    def _preview_detections_consistent(reference, current):
        if len(reference) != len(current) or not current:
            return False
        used = set()
        for detection in current:
            best = None
            for index, old in enumerate(reference):
                if index in used:
                    continue
                distance = math.hypot(
                    detection["center_mm"][0] - old["center_mm"][0],
                    detection["center_mm"][1] - old["center_mm"][1],
                )
                if best is None or distance < best[0]:
                    best = (distance, index, old)
            if best is None:
                return False
            distance, index, old = best
            used.add(index)
            area_change = abs(
                float(detection["area_mm2"]) - float(old["area_mm2"])
            ) / max(float(old["area_mm2"]), 1.0)
            if distance > 3.0 or area_change > 0.12:
                return False
        return True

    def _record_preview_sample(self, result, frame_id, mode, state):
        if state not in ("WAIT_START", "DONE", "SAFE_STOP", "ERROR"):
            return
        detections = result.get("detections", [])
        valid = bool(
            result.get("paper") is not None
            and result.get("regions") is not None
            and self._preview_count_valid(mode, detections)
        )
        with self.lock:
            if self.mode != mode or self.state != state:
                return
            if not valid:
                self.preview_samples.clear()
                if self.preview_plan is None and self.preview_status in (
                    "collecting",
                    "ready_to_plan",
                ):
                    self.preview_status = "collecting"
                return
            if self.preview_samples and not self._preview_detections_consistent(
                self.preview_samples[0]["detections"],
                detections,
            ):
                self.preview_samples.clear()
            self.preview_samples.append(
                {
                    "frame": result["frame"].copy(),
                    "paper": result["paper"],
                    "regions": result["regions"],
                    "detections": result["detections"],
                    "frame_id": int(frame_id),
                }
            )
            if self.preview_plan is None and self.preview_status in (
                "collecting",
                "ready_to_plan",
            ):
                self.preview_status = (
                    "ready_to_plan"
                    if len(self.preview_samples) >= self.preview_required_samples
                    else "collecting"
                )

    @staticmethod
    def _preview_matches_scene(plan, detections, maximum_drift_mm=6.0):
        pieces = plan.get("pieces", []) if plan else []
        if not pieces or len(pieces) != len(detections):
            return False
        reference = [
            {
                "center_mm": item["source_center_mm"],
                "area_mm2": 1.0,
            }
            for item in pieces
        ]
        used = set()
        for detection in detections:
            distances = [
                (
                    math.hypot(
                        detection["center_mm"][0] - item["center_mm"][0],
                        detection["center_mm"][1] - item["center_mm"][1],
                    ),
                    index,
                )
                for index, item in enumerate(reference)
                if index not in used
            ]
            if not distances:
                return False
            distance, index = min(distances)
            used.add(index)
            if distance > maximum_drift_mm:
                return False
        return True

    def request_plan_preview(self, mode=None):
        with self.lock:
            if mode and mode != self.mode:
                return False, "请先切换到所选任务", None
            if self.state not in ("WAIT_START", "DONE", "SAFE_STOP", "ERROR"):
                return False, "任务运行中不能生成规划预览", None
            if self.execution_thread and self.execution_thread.is_alive():
                return False, "上一轮执行线程尚未结束", None
            if self.preview_status == "planning":
                return False, "规划预览正在生成", self.preview_id
            if not self.camera.health()["connected"]:
                return False, "摄像头尚未就绪", None
            if self.vision.manual_paper_quad is None:
                return False, "请先手动标定 A4 纸框", None
            if not self.vision.manual_paper_valid:
                return False, "手动纸框当前无效", None
            if len(self.preview_samples) < self.preview_required_samples:
                return (
                    False,
                    "正在采集预览帧 {}/{}".format(
                        len(self.preview_samples),
                        self.preview_required_samples,
                    ),
                    None,
                )

            self.preview_generation += 1
            generation = self.preview_generation
            preview_id = "preview-{:06d}".format(generation)
            samples = list(self.preview_samples)[-self.preview_required_samples :]
            source_frame_id = int(samples[-1]["frame_id"])
            preview_mode = self.mode
            self.preview_plan = None
            self.preview_status = "planning"
            self.preview_error = ""
            self.preview_mode = preview_mode
            self.preview_id = preview_id
            self.preview_started_at = time.monotonic()
            self.preview_generated_at = 0.0
            self.preview_source_frame_id = source_frame_id
            self.preview_invalid_frames = 0
            self.preview_thread = threading.Thread(
                target=self._build_plan_preview,
                args=(
                    generation,
                    preview_id,
                    preview_mode,
                    samples,
                    source_frame_id,
                ),
                name="puzzle-plan-preview",
                daemon=True,
            )
            self.preview_thread.start()
            self.result_message = "正在生成规划预览（不发送下位机）"
            self.add_event(
                "info",
                "开始生成规划预览（NO TX）",
                {"preview_id": preview_id, "mode": preview_mode},
            )
            return True, "规划预览已开始，不会发送下位机", preview_id

    def _build_plan_preview(
        self,
        generation,
        preview_id,
        mode,
        samples,
        source_frame_id,
    ):
        plan = None
        error_message = ""
        try:
            with self.vision_lock:
                previous_plan = self.vision.last_plan
                previous_mode = self.vision.last_plan_mode
                previous_error = self.vision.last_plan_error
                try:
                    fused = self.vision.fuse_stable_results(
                        samples,
                        mode,
                        state="PLAN PREVIEW",
                    )
                    if fused is None:
                        error_message = "多帧融合失败，请保持碎片静止"
                    else:
                        plan = self.vision.plan(
                            mode,
                            fused["detections"],
                            fused["paper"],
                            fused["regions"],
                        )
                        if plan is None:
                            error_message = (
                                self.vision.last_plan_error
                                or "未找到满足约束的规划预览"
                            )
                finally:
                    self.vision.last_plan = previous_plan
                    self.vision.last_plan_mode = previous_mode
                    self.vision.last_plan_error = previous_error
        except Exception as error:
            error_message = "规划预览异常：{}".format(error)

        with self.lock:
            if generation != self.preview_generation:
                return
            if self.mode != mode or self.state not in (
                "WAIT_START",
                "DONE",
                "SAFE_STOP",
                "ERROR",
            ):
                return
            if plan is None:
                self.preview_plan = None
                self.preview_status = "error"
                self.preview_error = error_message or "规划预览失败"
                self.result_message = self.preview_error
                self.add_event(
                    "warning",
                    "规划预览失败（未发送）",
                    {"preview_id": preview_id, "error": self.preview_error},
                )
                return

            plan["fusion_frames"] = len(samples)
            plan["kind"] = "preview"
            plan["preview"] = True
            plan["source_frame_id"] = int(source_frame_id)
            self.preview_plan = plan
            self.preview_status = "ready"
            self.preview_error = ""
            self.preview_generated_at = time.monotonic()
            elapsed_ms = int(
                round((self.preview_generated_at - self.preview_started_at) * 1000.0)
            )
            self.result_message = "规划预览完成：{} 步（未发送下位机）".format(
                len(plan.get("steps", []))
            )
            self.add_event(
                "success",
                "规划预览完成（NO TX）",
                {
                    "preview_id": preview_id,
                    "pieces": len(plan.get("steps", [])),
                    "score": round(float(plan.get("score", 0.0)), 3),
                    "elapsed_ms": elapsed_ms,
                },
            )

    def clear_plan_preview(self):
        with self.lock:
            if self.state not in ("WAIT_START", "DONE", "SAFE_STOP", "ERROR"):
                return False, "任务运行中不能清除规划预览"
            had_preview = bool(
                self.preview_plan is not None
                or self.preview_status in ("planning", "ready", "error", "stale")
            )
            self._clear_plan_preview_locked(clear_samples=False)
            if had_preview:
                self.result_message = "规划预览已清除（未发送下位机）"
                self.add_event("info", "规划预览已清除（NO TX）")
            return True, "规划预览已清除，不会发送下位机"

    def start_run(self, mode=None, idempotency_key=None):
        with self.lock:
            if idempotency_key and idempotency_key == self.last_idempotency_key:
                return True, "任务已经启动", self.run_id
            if time.monotonic() < self.start_inhibit_until:
                return False, "安全停止指令刚刚生效，请稍候再开始", self.run_id
            if self.execution_thread and self.execution_thread.is_alive():
                return False, "上一轮停止动作尚未完成，请稍候", self.run_id
            if self.preview_status == "planning":
                return False, "规划预览生成中，请稍候", self.run_id
            if self.state not in (
                "WAIT_START",
                "DONE",
            ):
                return False, "当前状态不能开始新任务", self.run_id
            if mode:
                if mode not in MODE_METADATA:
                    return False, "未知任务模式", None
                self.mode = mode
            camera_health = self.camera.health()
            if not camera_health["connected"]:
                return False, "摄像头尚未就绪", None
            if self.vision.manual_paper_quad is None:
                return False, "请先手动标定 A4 纸框", None
            if not self.vision.manual_paper_valid:
                return False, "手动纸框当前无效，请重新放好黑色 A4 或重新标定", None

            motion_status = self.motion.status()
            motion_mode = str(
                self.config["motion"].get("mode", "simulation")
            ).lower()
            motion_ready = bool(
                motion_status.get(
                    "ready",
                    motion_status.get("connected", False),
                )
            )
            if motion_mode == "serial" and not motion_ready:
                return (
                    False,
                    "STM32 尚未 READY：{}".format(
                        motion_status.get("stm32", "OFFLINE")
                    ),
                    None,
                )

            self._clear_plan_preview_locked(clear_samples=True)
            now = datetime.datetime.now()
            self.run_id = now.strftime("%Y%m%d-%H%M%S-%f")
            self.run_started_at = time.monotonic()
            self.run_finished_at = None
            self.last_idempotency_key = idempotency_key
            self.run_abort_event.clear()
            self.motion.prepare()
            self.plan = None
            self.planning_snapshot = None
            self.plan_error = ""
            self.plan_attempts = 0
            self.last_plan_attempt = 0.0
            self.capture_burst_count = 0
            self.stable_samples.clear()
            self.current_step = 0
            self.current_phase = "EXPOSURE"
            self.final_verify_started = 0.0
            self.verification_report = None
            self.time_limit_warning_emitted = False
            self.vision.last_plan = None
            self.vision.last_plan_mode = None
            self.vision.reset_stability()
            self._make_run_directory()
            frame, _, _ = self.camera.get_latest(copy=True)
            self._save_frame("01_start.jpg", frame)
            self._set_state("EXPOSURE_SETTLE", "等待遮挡移除后的曝光稳定")
            self.add_event(
                "info",
                "任务计时开始",
                {"run_id": self.run_id, "mode": self.mode},
            )
            return True, "任务已启动", self.run_id

    def abort_run(self, reason="操作员安全停止"):
        reason = str(reason or "操作员安全停止")
        reason = "".join(
            character
            for character in reason
            if character >= " " and character not in "\r\n"
        )[:160] or "操作员安全停止"
        with self.lock:
            self.start_inhibit_until = max(
                self.start_inhibit_until,
                time.monotonic() + 1.0,
            )
            self.run_abort_event.set()
            self.motion.abort("WEB_STOP")
            if self.state in ("WAIT_START", "DONE", "SAFE_STOP"):
                return True, "当前没有正在执行的任务"
            self.run_finished_at = time.monotonic()
            self.current_phase = "ABORTED"
            self._set_state("SAFE_STOP", reason)
            self._write_result(False, reason)
            return True, reason

    def reset(self):
        with self.lock:
            if self.state in ("EXECUTE", "PLAN"):
                return False, "执行中请先安全停止"
            if self.execution_thread and self.execution_thread.is_alive():
                return False, "停止动作尚未完成，请稍候复位"
            self.run_abort_event.clear()
            self._clear_plan_preview_locked(clear_samples=True)
            self.motion.prepare()
            self.run_started_at = None
            self.run_finished_at = None
            self.run_id = None
            self.run_directory = None
            self.last_idempotency_key = None
            self.plan = None
            self.planning_snapshot = None
            self.plan_error = ""
            self.current_step = 0
            self.current_phase = "IDLE"
            self.vision.last_plan = None
            self.vision.last_plan_mode = None
            self.vision.reset_stability()
            self.stable_samples.clear()
            self.verification_report = None
            self.time_limit_warning_emitted = False
            target_state = (
                "WAIT_START"
                if self.camera.health()["connected"]
                else "WAIT_CAMERA"
            )
            self._set_state(target_state, "系统已复位")
            return True, "系统已复位"

    def capture_background(self):
        frame, _, _ = self.camera.get_latest(copy=True)
        ok, message = self.vision.capture_background(frame)
        if ok:
            with self.lock:
                self.plan = None
                self._clear_plan_preview_locked(clear_samples=True)
                self.vision.last_plan = None
                self.vision.last_plan_mode = None
            self.add_event("info", "已保存空工作区背景", {"path": message})
            return True, "背景图已保存"
        self.add_event("error", "背景保存失败", {"error": message})
        return False, message

    def _time_budget_expired(self):
        if self.run_started_at is None:
            return False
        limit = float(self.config["system"].get("time_limit_seconds", 120))
        return time.monotonic() - self.run_started_at >= limit

    def _watchdog_loop(self):
        while not self.stop_event.wait(0.10):
            self._enforce_safety_limits()

    def _enforce_safety_limits(self):
        now = time.monotonic()
        with self.lock:
            if self.state not in ACTIVE_STATES:
                return
            if self._time_budget_expired():
                limit = float(
                    self.config["system"].get("time_limit_seconds", 120)
                )
                action = str(
                    self.config["system"].get(
                        "time_limit_action",
                        "warn_only",
                    )
                ).lower()
                if action == "safe_stop":
                    self.run_abort_event.set()
                    self.motion.abort("TIMEOUT")
                    self.run_finished_at = now
                    self.current_phase = "TIMEOUT"
                    self._set_state(
                        "SAFE_STOP",
                        "超过 {:.0f} 秒，已安全停止".format(limit),
                    )
                    self._write_result(False, "time limit exceeded")
                    return
                if not self.time_limit_warning_emitted:
                    self.time_limit_warning_emitted = True
                    self.add_event(
                        "warning",
                        "超过 {:.0f} 秒，任务继续执行".format(limit),
                        {
                            "policy": "warn_only",
                            "elapsed_seconds": round(self.elapsed_seconds(), 2),
                        },
                    )
            camera_health = self.camera.health()
            if not camera_health["connected"]:
                self.run_abort_event.set()
                self.motion.abort("CAMERA_LOST")
                self.run_finished_at = now
                self.current_phase = "CAMERA_LOST"
                self._set_state("SAFE_STOP", "摄像头画面中断，已安全停止")
                self._write_result(False, "camera stream lost")

    def _loop(self):
        preview_interval = 1.0 / max(
            float(self.config["camera"].get("preview_fps", 12)),
            1.0,
        )
        try:
            while not self.stop_event.is_set():
                frame, frame_id, _ = self.camera.get_latest(copy=True)
                if frame is None:
                    if self.state in ("BOOT", "WAIT_CAMERA"):
                        self._set_state("WAIT_CAMERA", "等待 USB 摄像头")
                    self._publish_placeholder(preview_interval)
                    self._read_system_metrics()
                    self.stop_event.wait(0.08)
                    continue

                if self.state in ("BOOT", "WAIT_CAMERA"):
                    self._set_state("WAIT_START", "摄像头就绪，选择任务后开始")
                if frame_id == self.last_processed_frame_id:
                    self.stop_event.wait(0.012)
                    continue
                self.last_processed_frame_id = frame_id
                self.latest_frame = frame

                with self.lock:
                    mode = self.mode
                    state = self.state
                    plan = self.plan or self.preview_plan
                    overlay_state = (
                        "PLAN PREVIEW // NO TX"
                        if self.plan is None and self.preview_plan is not None
                        else state
                    )
                with self.vision_lock:
                    result = self.vision.process(
                        frame,
                        mode,
                        overlay_state,
                        plan,
                    )
                with self.lock:
                    self.latest_result = result
                    if self.preview_plan is not None and self.plan is None:
                        if self._preview_matches_scene(
                            self.preview_plan,
                            result.get("detections", []),
                        ):
                            self.preview_invalid_frames = 0
                        else:
                            self.preview_invalid_frames += 1
                            if self.preview_invalid_frames >= 3:
                                self._clear_plan_preview_locked(clear_samples=True)
                                self.preview_status = "stale"
                                self.preview_error = "检测到碎片位置变化，请重新规划预览"
                                self.result_message = self.preview_error
                                self.add_event(
                                    "warning",
                                    "场景变化，规划预览已撤销（NO TX）",
                                )
                self._record_preview_sample(result, frame_id, mode, state)
                self._advance_state_machine(result)

                now = time.monotonic()
                if now - self.last_preview_encode >= preview_interval:
                    self._publish_frame(result["annotated"])
                    self.last_preview_encode = now
                self._read_system_metrics()
                self.stop_event.wait(0.005)
        except Exception as error:
            traceback.print_exc()
            with self.lock:
                self.plan_error = str(error)
                self._set_state("ERROR", "视觉线程故障：{}".format(error))
                self._write_result(False, str(error))

    def _record_stable_sample(self, result, count_valid):
        if result.get("paper") is None or not count_valid:
            self.stable_samples.clear()
            return
        if int(result.get("stable_count", 0)) == 0:
            self.stable_samples.clear()
        self.stable_samples.append(result)

    def _advance_state_machine(self, result):
        now = time.monotonic()
        with self.lock:
            state = self.state

            if state == "EXPOSURE_SETTLE":
                settle = float(
                    self.config["vision"].get("exposure_settle_seconds", 0.5)
                )
                if now - self.run_started_at >= settle:
                    self.vision.reset_stability()
                    self.stable_samples.clear()
                    self.capture_burst_count = 0
                    self.current_phase = "CAPTURE"
                    self._set_state("CAPTURE_BURST", "连续采样确认场景")
                return

            if state == "CAPTURE_BURST":
                detections = result["detections"]
                count_valid = (
                    len(detections) == 4
                    if self.mode == "fixed"
                    else 1 <= len(detections) <= 4
                )
                self._record_stable_sample(result, count_valid)
                self.capture_burst_count += 1
                if self.capture_burst_count >= 4:
                    self.current_phase = "DETECT"
                    self._set_state("DETECT_STABLE", "等待碎片稳定")
                return

            if state == "DETECT_STABLE":
                detections = result["detections"]
                if self.mode == "fixed":
                    count_valid = len(detections) == 4
                else:
                    count_valid = 1 <= len(detections) <= 4
                self._record_stable_sample(result, count_valid)
                if result["paper"] is None:
                    self.result_message = "未检测到横屏黑色 A4 工作区"
                elif not count_valid:
                    expected = "4" if self.mode == "fixed" else "1–4"
                    self.result_message = "等待 {} 片碎片，当前 {}".format(
                        expected,
                        len(detections),
                    )
                elif result["stable"] and len(self.stable_samples) >= int(
                    self.config.get("verification", {}).get(
                        "fusion_frames",
                        10,
                    )
                ):
                    fused = self.vision.fuse_stable_results(
                        list(self.stable_samples),
                        self.mode,
                        state="PLAN",
                    )
                    if fused is None:
                        self.result_message = "多帧融合失败，继续采样"
                        self.vision.reset_stability()
                        self.stable_samples.clear()
                        return
                    self.current_phase = "PLAN"
                    self.planning_snapshot = {
                        "detections": fused["detections"],
                        "paper": fused["paper"],
                        "regions": fused["regions"],
                        "annotated": fused["annotated"].copy(),
                        "fusion_frames": int(fused["fusion_frames"]),
                    }
                    self._save_frame("02_fused.jpg", fused["annotated"])
                    self._set_state("PLAN", "场景稳定，开始全局规划")
                else:
                    self.result_message = "碎片稳定确认 {}/{}".format(
                        result["stable_count"],
                        int(self.config["vision"].get("stable_frames", 10)),
                    )
                return

            if state == "PLAN":
                if now - self.last_plan_attempt < 0.25:
                    return
                self.last_plan_attempt = now
                self.plan_attempts += 1
                planning_snapshot = self.planning_snapshot

        if state == "PLAN":
            if planning_snapshot is None:
                with self.lock:
                    self.vision.reset_stability()
                    self._set_state("DETECT_STABLE", "稳定场景快照已失效，重新检测")
                return
            plan = self.vision.plan(
                self.mode,
                planning_snapshot["detections"],
                planning_snapshot["paper"],
                planning_snapshot["regions"],
            )
            with self.lock:
                if self.state != "PLAN":
                    return
                if plan is None:
                    self.plan_error = (
                        getattr(self.vision, "last_plan_error", "")
                        or "未找到满足矩形约束的方案"
                    )
                    self.result_message = self.plan_error
                    self.add_event(
                        "warning",
                        "规划未通过，继续采样",
                        {"attempt": self.plan_attempts},
                    )
                    self.vision.reset_stability()
                    self.stable_samples.clear()
                    self.planning_snapshot = None
                    self._set_state("DETECT_STABLE", self.plan_error)
                    return
                plan["fusion_frames"] = int(
                    planning_snapshot.get("fusion_frames", 1)
                )
                self.plan = plan
                self.plan_error = ""
                self.current_phase = "EXECUTE"
                self._save_plan(plan, planning_snapshot["annotated"])
                self.add_event(
                    "info",
                    "规划完成",
                    {
                        "pieces": len(plan["steps"]),
                        "score": round(plan["score"], 3),
                        "elapsed_ms": plan["elapsed_ms"],
                    },
                )
                self._set_state("EXECUTE", "开始执行 {} 个搬运步骤".format(len(plan["steps"])))
                self._start_execution()
            return

        with self.lock:
            if state == "FINAL_VERIFY":
                if self.final_verify_started == 0.0:
                    self.final_verify_started = now
                simulation = (
                    self.config["motion"].get("mode") == "simulation"
                )
                if simulation:
                    if now - self.final_verify_started < 0.75:
                        return
                    message = "仿真执行完成，视觉方案已生成"
                else:
                    report = self.verification_report
                    if report is None:
                        self.current_phase = "FINAL_VERIFY_BURST"
                        self.result_message = "连续多帧检查最终目标"
                        return
                    if not report.get("passed"):
                        self.run_finished_at = now
                        self.current_phase = "VERIFY_FAILED"
                        message = "最终视觉复检超差，已安全停止"
                        self._set_state("ERROR", message)
                        self._write_result(False, message)
                        self.add_event("error", message, report)
                        return
                    message = "执行完成，最终复检通过"

                self.run_finished_at = now
                self.current_phase = "DONE"
                self._set_state("DONE", message)
                self._save_frame("03_final.jpg", result["annotated"])
                self._write_result(True, message)
                self.add_event(
                    "success",
                    "任务完成",
                    {"elapsed_seconds": round(self.elapsed_seconds(), 2)},
                )
                self.completion_sound.play_async(self.run_id)

    def _start_execution(self):
        if self.execution_thread and self.execution_thread.is_alive():
            return
        if self.run_abort_event.is_set():
            return
        plan_id = self.run_id
        plan = self.plan
        self.execution_thread = threading.Thread(
            target=self._execute_plan,
            args=(plan_id, plan),
            name="puzzle-execution",
            daemon=True,
        )
        self.execution_thread.start()

    @staticmethod
    def _public_verification(report):
        if report is None:
            return None
        public = {}
        for key, value in report.items():
            if key.startswith("_"):
                continue
            if isinstance(value, float) and not np.isfinite(value):
                value = None
            public[key] = value
        return public

    def _collect_target_verification(self, completed_order, frame_count):
        verification_config = self.config.get("verification", {})
        timeout = float(
            verification_config.get("frame_timeout_seconds", 2.5)
        )
        deadline = time.monotonic() + timeout
        masks = []
        paper = None
        seen_frame_id = self.last_processed_frame_id

        while (
            len(masks) < int(frame_count)
            and time.monotonic() < deadline
            and not self.stop_event.is_set()
            and not self.run_abort_event.is_set()
        ):
            with self.lock:
                frame_id = self.last_processed_frame_id
                result = self.latest_result
            if (
                frame_id != seen_frame_id
                and result is not None
                and result.get("paper") is not None
                and result.get("regions") is not None
            ):
                seen_frame_id = frame_id
                paper = result["paper"]
                masks.append(
                    self.vision.target_piece_mask(
                        result["frame"],
                        result["paper"],
                        result["regions"],
                    )
                )
                continue
            self.run_abort_event.wait(0.02)

        if paper is None or len(masks) < int(frame_count):
            return {
                "passed": False,
                "reason": "target verification frame timeout",
                "frames": len(masks),
                "completed_order": int(completed_order),
            }

        report = self.vision.verify_target_masks(
            masks,
            paper,
            self.plan,
            completed_order,
        )
        observed = report.get("_observed_mask")
        expected = report.get("_expected_mask")
        if self.run_directory:
            suffix = "final" if completed_order >= len(
                self.plan.get("steps", [])
            ) else "step_{:02d}".format(int(completed_order))
            self._save_frame("verify_{}_observed.jpg".format(suffix), observed)
            self._save_frame("verify_{}_expected.jpg".format(suffix), expected)
        return report

    def _verify_placed_step(self, step):
        verification_config = self.config.get("verification", {})
        if (
            self.config["motion"].get("mode") == "simulation"
            or not verification_config.get("step_enabled", True)
        ):
            return True, "step verification bypassed"

        with self.lock:
            self.current_phase = "VISION_VERIFY"
            self.result_message = "第 {}/{} 步：连续多帧视觉复检".format(
                step["order"],
                len(self.plan.get("steps", [])),
            )
        report = self._collect_target_verification(
            int(step["order"]),
            int(verification_config.get("step_frames", 5)),
        )
        public_report = self._public_verification(report)
        with self.lock:
            self.verification_report = public_report
            self.add_event(
                "info" if report.get("passed") else "error",
                "第 {} 步视觉复检{}".format(
                    step["order"],
                    "通过" if report.get("passed") else "失败",
                ),
                public_report,
            )
        if report.get("passed"):
            return True, "step placement verified"
        return (
            False,
            "第 {} 步视觉复检超差，已停止等待校正".format(step["order"]),
        )

    def _execute_plan(self, plan_id, plan):
        try:
            ok, message = self.motion.execute(
                plan_id,
                plan,
                lambda step, phase: self._motion_progress(
                    plan_id,
                    step,
                    phase,
                ),
                self._verify_placed_step,
                lambda step: self._final_place_completed(plan_id, step),
            )
        except Exception as error:
            ok, message = False, str(error)
        with self.lock:
            if plan_id != self.run_id or self.state != "EXECUTE":
                return
            if not ok:
                self.plan_error = message
                self.run_finished_at = time.monotonic()
                self.current_phase = "FAULT"
                self._set_state("ERROR", "执行失败：{}".format(message))
                self._write_result(False, message)
                return
            final_verification_enabled = bool(
                self.config.get("verification", {}).get(
                    "final_enabled",
                    True,
                )
            )
            if not final_verification_enabled:
                self.run_finished_at = time.monotonic()
                self.current_phase = "DONE"
                self.verification_report = None
                message = "执行完成（最终视觉复检已关闭）"
                self._set_state("DONE", message)
                self._write_result(True, message)
                self.add_event(
                    "success",
                    "任务完成",
                    {
                        "elapsed_seconds": round(self.elapsed_seconds(), 2),
                        "final_verification": "disabled",
                    },
                )
                self.completion_sound.play_async(self.run_id)
                return
            self.current_phase = "VERIFY"
            self.final_verify_started = time.monotonic()
            self.verification_report = None
            self._set_state("FINAL_VERIFY", "搬运完成，检查目标矩形")

        if self.config["motion"].get("mode") != "simulation":
            report = self._collect_target_verification(
                len(plan.get("steps", [])),
                int(
                    self.config.get("verification", {}).get(
                        "final_frames",
                        7,
                    )
                ),
            )
            with self.lock:
                if plan_id != self.run_id or self.state != "FINAL_VERIFY":
                    return
                self.verification_report = self._public_verification(report)

    def _final_place_completed(self, plan_id, step):
        with self.lock:
            if (
                plan_id != self.run_id
                or self.state != "EXECUTE"
                or self.run_abort_event.is_set()
            ):
                return
            self.current_step = int(step["order"])
            self.current_phase = "FINAL_PLACE_DONE"
            self.result_message = "最后一片已放置，正在回原点"
            run_id = self.run_id
            self.add_event(
                "success",
                "最后一片已放置，立即播放完成提示音",
                {
                    "step": int(step["order"]),
                    "piece_id": int(step["piece_id"]),
                },
            )
        self.completion_sound.play_async(run_id)

    def _motion_progress(self, plan_id, step, phase):
        with self.lock:
            if plan_id != self.run_id or self.state != "EXECUTE":
                return
            self.current_step = int(step["order"])
            self.current_phase = phase
            phase_labels = {
                "PICK": "抓取",
                "MOVE": "移动",
                "PLACE": "放置",
                "VERIFY": "复检",
                "SEND": "下发",
            }
            self.result_message = "第 {}/{} 步：{} P{}".format(
                step["order"],
                len(self.plan.get("steps", [])) if self.plan else 0,
                phase_labels.get(phase, phase),
                step["piece_id"],
            )
            self.add_event(
                "info",
                self.result_message,
                {
                    "step": step["order"],
                    "piece_id": step["piece_id"],
                    "phase": phase,
                },
            )

    def _save_plan(self, plan, annotated):
        if not self.run_directory:
            return
        serializable = {
            key: value
            for key, value in plan.items()
            if key != "pieces"
        }
        try:
            with open(
                os.path.join(self.run_directory, "plan.json"),
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(serializable, handle, ensure_ascii=False, indent=2)
        except Exception:
            pass
        self._save_frame("02_plan.jpg", annotated)

    def _write_result(self, success, message):
        if not self.run_directory:
            return
        payload = {
            "run_id": self.run_id,
            "mode": self.mode,
            "success": bool(success),
            "state": self.state,
            "message": message,
            "elapsed_seconds": round(self.elapsed_seconds(), 3),
            "finished_at": datetime.datetime.now().isoformat(),
            "plan": self._public_plan(),
        }
        try:
            temporary = os.path.join(self.run_directory, "result.json.tmp")
            target = os.path.join(self.run_directory, "result.json")
            with open(temporary, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
            os.replace(temporary, target)
        except Exception:
            pass

    def _publish_frame(self, frame):
        width = int(self.config["camera"].get("preview_width", 960))
        height = int(self.config["camera"].get("preview_height", 540))
        if frame.shape[1] != width or frame.shape[0] != height:
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        quality = int(self.config["camera"].get("jpeg_quality", 76))
        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), quality],
        )
        if not ok:
            return
        data = encoded.tobytes()
        with self.jpeg_condition:
            self.jpeg_bytes = data
            self.snapshot_bytes = data
            self.jpeg_version += 1
            self.jpeg_timestamp = time.monotonic()
            self.jpeg_condition.notify_all()

    def _publish_placeholder(self, preview_interval):
        now = time.monotonic()
        if now - self.last_preview_encode < preview_interval:
            return
        self._publish_frame(self.camera.placeholder())
        self.last_preview_encode = now

    def wait_for_jpeg(self, after_version=0, timeout=2.0):
        with self.jpeg_condition:
            if self.jpeg_version <= after_version:
                self.jpeg_condition.wait(timeout=timeout)
            return self.jpeg_bytes, self.jpeg_version

    def snapshot(self):
        with self.jpeg_condition:
            return self.snapshot_bytes

    def diagnostic_snapshot(self, kind):
        with self.lock:
            result = self.latest_result
            if result is None:
                return None
            if kind == "raw":
                image = result.get("frame")
            elif kind == "mask":
                image = result.get("mask")
            else:
                return None
            if image is None:
                return None
            image = image.copy()

        ok, encoded = cv2.imencode(
            ".jpg",
            image,
            [int(cv2.IMWRITE_JPEG_QUALITY), 94],
        )
        return encoded.tobytes() if ok else None

    def calibration_snapshot(self):
        frame, _, _ = self.camera.get_latest(copy=True)
        if frame is None:
            return None
        with self.vision_lock:
            frame = self.vision._prepare_frame(frame)
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return encoded.tobytes() if ok else None

    def _paper_calibration_path(self):
        return os.path.join(
            self.config["system"]["data_dir"],
            "calibration",
            "paper_quad.npy",
        )

    def _calibration_allowed(self):
        execution_idle = not (
            self.execution_thread and self.execution_thread.is_alive()
        )
        return (
            self.state in ("WAIT_START", "DONE", "SAFE_STOP", "ERROR")
            and execution_idle
            and self.preview_status != "planning"
        )

    @staticmethod
    def _atomic_save_quad(path, quad):
        directory = os.path.dirname(path)
        os.makedirs(directory, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=directory,
                prefix=".paper_quad-",
                suffix=".npy",
                delete=False,
            ) as handle:
                temporary = handle.name
                np.save(handle, quad, allow_pickle=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, 0o644)
            os.replace(temporary, path)
            temporary = None
        finally:
            if temporary and os.path.exists(temporary):
                try:
                    os.remove(temporary)
                except OSError:
                    pass

    def set_paper_corners(self, corners_px):
        with self.lock:
            if not self._calibration_allowed():
                return False, "任务运行或停止动作未完成时不能修改纸框标定"
            frame, _, _ = self.camera.get_latest(copy=True)
            if frame is None:
                return False, "摄像头画面不可用"
            try:
                raw_quad = np.asarray(corners_px, dtype=np.float32)
            except (TypeError, ValueError):
                return False, "纸框角点格式无效"
            if raw_quad.shape != (4, 2) or not np.all(np.isfinite(raw_quad)):
                return False, "需要恰好 4 个有限坐标角点"

            with self.vision_lock:
                prepared = self.vision._prepare_frame(frame)
                height, width = prepared.shape[:2]
                quad, message, _ = self.vision.normalize_manual_paper_quad(
                    raw_quad,
                    width,
                    height,
                )
                if quad is None:
                    return False, message
                valid, message, metrics = self.vision.validate_manual_paper_quad(
                    prepared,
                    quad,
                )
                if not valid:
                    return False, message
                path = self._paper_calibration_path()
                try:
                    self._atomic_save_quad(path, quad)
                except OSError as error:
                    self.add_event(
                        "error",
                        "纸框标定保存失败",
                        {"error": str(error)},
                    )
                    return False, "纸框标定保存失败：{}".format(error)

                self.vision.manual_paper_quad = quad.copy()
                self.vision.manual_paper_valid = True
                self.vision.manual_paper_invalid_frames = 0
                self.vision.manual_paper_color_coverage = float(
                    metrics["color_coverage"]
                )
                self.vision.paper_locked_quad = None
                self.vision.paper_invalid_frames = 0
                self.vision.paper_quad_samples.clear()
                self.vision.reset_stability()
                self.stable_samples.clear()
                self.plan = None
                self._clear_plan_preview_locked(clear_samples=True)
                self.vision.last_plan = None
                self.vision.last_plan_mode = None
            self.add_event(
                "info",
                "手动纸框标定已保存",
                {"path": path},
            )
            self.result_message = "纸框标定已保存"
            return True, "纸框标定已保存"

    def clear_paper_corners(self):
        with self.lock:
            if not self._calibration_allowed():
                return False, "任务运行或停止动作未完成时不能清除纸框标定"
            path = self._paper_calibration_path()
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            except OSError as error:
                self.add_event(
                    "error",
                    "纸框标定清除失败",
                    {"error": str(error)},
                )
                return False, "纸框标定清除失败：{}".format(error)

            with self.vision_lock:
                self.vision.manual_paper_quad = None
                self.vision.manual_paper_valid = False
                self.vision.manual_paper_invalid_frames = 0
                self.vision.manual_paper_color_coverage = None
                self.vision.paper_locked_quad = None
                self.vision.paper_invalid_frames = 0
                self.vision.paper_quad_samples.clear()
                self.vision.reset_stability()
                self.stable_samples.clear()
                self.plan = None
                self._clear_plan_preview_locked(clear_samples=True)
                self.vision.last_plan = None
                self.vision.last_plan_mode = None
            self.add_event("info", "已清除手动纸框标定")
            self.result_message = "纸框标定已清除，请重新手动标定"
            return True, "纸框标定已清除，请重新手动标定"

    def _load_manual_calibration(self):
        path = self._paper_calibration_path()
        if not os.path.isfile(path):
            return
        try:
            quad = np.load(path, allow_pickle=False)
            frame, _, _ = self.camera.get_latest(copy=True)
            if frame is not None:
                prepared = self.vision._prepare_frame(frame)
                height, width = prepared.shape[:2]
            else:
                camera_width = int(self.config["camera"].get("width", 1280))
                camera_height = int(self.config["camera"].get("height", 720))
                if int(self.config["camera"].get("rotate_degrees", 0)) % 180:
                    camera_width, camera_height = camera_height, camera_width
                width = int(self.config["vision"].get("detect_width", 560))
                height = max(int(round(camera_height * width / camera_width)), 1)
            quad, message, _ = self.vision.normalize_manual_paper_quad(
                quad,
                width,
                height,
            )
            if quad is None:
                raise ValueError(message)
            self.vision.manual_paper_quad = quad.copy()
            self.vision.manual_paper_valid = False
            self.vision.manual_paper_invalid_frames = 0
            self.vision.manual_paper_color_coverage = None
            self.add_event("info", "已加载手动纸框标定", {"path": path})
        except (OSError, TypeError, ValueError) as error:
            self.add_event(
                "warning",
                "手动纸框标定文件无效，未加载",
                {"path": path, "error": str(error)},
            )

    def _read_system_metrics(self):
        now = time.monotonic()
        if now - self.last_metrics_read < 2.0:
            return
        self.last_metrics_read = now
        temperatures = []
        thermal_root = "/sys/class/thermal"
        try:
            for name in os.listdir(thermal_root):
                if not name.startswith("thermal_zone"):
                    continue
                path = os.path.join(thermal_root, name, "temp")
                with open(path, "r", encoding="ascii") as handle:
                    value = float(handle.read().strip())
                if value > 1000.0:
                    value /= 1000.0
                if 0.0 < value < 150.0:
                    temperatures.append(value)
        except Exception:
            pass
        try:
            usage = shutil.disk_usage(self.config["system"]["data_dir"])
            free_gb = usage.free / (1024.0 ** 3)
        except Exception:
            free_gb = None
        with self.lock:
            self.system_metrics["temperature_c"] = (
                round(max(temperatures), 1) if temperatures else None
            )
            self.system_metrics["disk_free_gb"] = (
                round(free_gb, 1) if free_gb is not None else None
            )

    def elapsed_seconds(self):
        if self.run_started_at is None:
            return 0.0
        end = self.run_finished_at or time.monotonic()
        return max(0.0, end - self.run_started_at)

    def _public_plan(self, plan=None, kind=None):
        if plan is None:
            plan = self.plan
        if not plan:
            return None
        if kind is None:
            kind = "preview" if plan is self.preview_plan else "run"
        return {
            "kind": kind,
            "preview": kind == "preview",
            "mode": plan.get("mode"),
            "score": round(float(plan.get("score", 0.0)), 3),
            "geometry_score": round(
                float(plan.get("geometry_score", 0.0)),
                3,
            ),
            "texture_score": round(
                float(plan.get("texture_score", 0.0)),
                3,
            ),
            "fill_gap": round(float(plan.get("fill_gap", 0.0)), 3),
            "long_side_mm": round(float(plan.get("long_side_mm", 0.0)), 1),
            "short_side_mm": round(float(plan.get("short_side_mm", 0.0)), 1),
            "confidence": round(float(plan.get("confidence", 0.0)), 3),
            "candidate_count": int(plan.get("candidate_count", 0)),
            "nodes": int(plan.get("nodes", 0)),
            "elapsed_ms": int(plan.get("elapsed_ms", 0)),
            "fusion_frames": int(plan.get("fusion_frames", 1)),
            "steps": plan.get("steps", []),
        }

    def capabilities(self):
        motion_mode = self.config["motion"].get("mode", "simulation")
        motion_status = self.motion.status()
        return {
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "platform": platform.machine(),
            "camera_backend": self.config["camera"].get("backend"),
            "motion_mode": motion_mode,
            "serial_motion_ready": bool(
                motion_mode == "serial"
                and self.config["motion"].get("calibration_valid")
                and motion_status.get(
                    "ready",
                    motion_status.get("connected", False),
                )
            ),
            "modes": list(MODE_METADATA.values()),
        }

    def status(self):
        with self.lock:
            limit = float(self.config["system"].get("time_limit_seconds", 120))
            elapsed = self.elapsed_seconds()
            remaining = max(0.0, limit - elapsed) if self.run_started_at else limit
            time_limit_exceeded = bool(
                self.run_started_at is not None and elapsed >= limit
            )
            overtime = max(0.0, elapsed - limit) if self.run_started_at else 0.0
            detections = (
                self.vision.public_detections(
                    self.latest_result.get("detections", [])
                )
                if self.latest_result
                else []
            )
            manual_quad = getattr(self.vision, "manual_paper_quad", None)
            manual_configured = manual_quad is not None
            manual_valid = bool(
                manual_configured and self.vision.manual_paper_valid
            )
            vision_status = {
                "frame_id": int(self.last_processed_frame_id),
                "paper_detected": bool(
                    self.latest_result and self.latest_result.get("paper")
                ),
                "paper_locked": bool(
                    manual_valid
                ),
                "paper_source": (
                    "manual" if manual_configured else "none"
                ),
                "manual_paper_configured": manual_configured,
                "manual_paper_valid": manual_valid,
                "manual_paper_invalid_frames": int(
                    getattr(self.vision, "manual_paper_invalid_frames", 0)
                ),
                "manual_paper_color_coverage": (
                    round(
                        float(self.vision.manual_paper_color_coverage),
                        3,
                    )
                    if self.vision.manual_paper_color_coverage is not None
                    else None
                ),
                "manual_paper_quad_px": (
                    [
                        [round(float(point[0]), 2), round(float(point[1]), 2)]
                        for point in manual_quad
                    ]
                    if manual_configured
                    else None
                ),
                "paper_quad_px": (
                    [
                        [
                            round(float(point[0]), 2),
                            round(float(point[1]), 2),
                        ]
                        for point in self.latest_result["paper"]["quad"]
                    ]
                    if self.latest_result
                    and self.latest_result.get("paper")
                    else None
                ),
                "pieces": len(detections),
                "stable": bool(
                    self.latest_result and self.latest_result.get("stable")
                ),
                "stable_count": int(
                    self.latest_result.get("stable_count", 0)
                    if self.latest_result
                    else 0
                ),
                "detect_fps": float(
                    self.latest_result.get("detect_fps", 0.0)
                    if self.latest_result
                    else 0.0
                ),
                "processing_ms": int(
                    self.latest_result.get("processing_ms", 0)
                    if self.latest_result
                    else 0
                ),
                "background_ready": bool(self.vision.background is not None),
            }
            display_plan = self.plan or self.preview_plan
            plan_source = (
                "run"
                if self.plan is not None
                else "preview"
                if self.preview_plan is not None
                else None
            )
            steps_total = len(self.plan.get("steps", [])) if self.plan else 0
            progress = 0.0
            if steps_total:
                progress = min(
                    1.0,
                    max(0.0, self.current_step / float(steps_total)),
                )
            if self.state == "DONE":
                progress = 1.0
            execution_idle = not (
                self.execution_thread and self.execution_thread.is_alive()
            )
            start_not_inhibited = time.monotonic() >= self.start_inhibit_until
            camera_status = self.camera.health()
            motion_status = self.motion.status()
            can_calibrate = bool(
                camera_status["connected"]
                and self.state in ("WAIT_START", "DONE", "SAFE_STOP", "ERROR")
                and execution_idle
                and self.preview_status != "planning"
            )
            paper_calibration_ready = bool(
                manual_configured and manual_valid
            )
            execution_idle = not (
                self.execution_thread and self.execution_thread.is_alive()
            )
            preview_idle_state = self.state in (
                "WAIT_START",
                "DONE",
                "SAFE_STOP",
                "ERROR",
            )
            preview_sample_count = len(self.preview_samples)
            preview_ready = bool(
                camera_status["connected"]
                and paper_calibration_ready
                and preview_idle_state
                and execution_idle
                and self.preview_status != "planning"
                and preview_sample_count >= self.preview_required_samples
            )
            preview_age = (
                max(0.0, time.monotonic() - self.preview_generated_at)
                if self.preview_generated_at
                else None
            )
            return {
                "name": self.config["system"].get("name"),
                "version": "1.0.0",
                "state": self.state,
                "state_label": STATE_LABELS.get(self.state, self.state),
                "ready": self.state
                in ("WAIT_START", "DONE", "SAFE_STOP", "ERROR"),
                "running": self.state
                not in (
                    "BOOT",
                    "WAIT_CAMERA",
                    "WAIT_START",
                    "DONE",
                    "SAFE_STOP",
                    "ERROR",
                ),
                "mode": self.mode,
                "mode_info": MODE_METADATA[self.mode],
                "run_id": self.run_id,
                "elapsed_seconds": round(elapsed, 1),
                "remaining_seconds": round(remaining, 1),
                "time_limit_seconds": int(limit),
                "time_limit_exceeded": time_limit_exceeded,
                "time_limit_action": str(
                    self.config["system"].get("time_limit_action", "warn_only")
                ),
                "overtime_seconds": round(overtime, 1),
                "current_phase": self.current_phase,
                "current_step": int(self.current_step),
                "steps_total": int(steps_total),
                "progress": round(progress, 3),
                "message": self.result_message,
                "controls": {
                    "can_start": bool(
                        camera_status["connected"]
                        and motion_status["connected"]
                        and motion_status.get(
                            "ready",
                            motion_status["connected"],
                        )
                        and self.state in ("WAIT_START", "DONE")
                        and execution_idle
                        and start_not_inhibited
                        and paper_calibration_ready
                        and self.preview_status != "planning"
                    ),
                    "can_abort": bool(
                        self.state
                        not in (
                            "BOOT",
                            "WAIT_CAMERA",
                            "WAIT_START",
                            "DONE",
                            "SAFE_STOP",
                            "ERROR",
                        )
                    ),
                    "can_reset": bool(
                        self.state
                        in (
                            "WAIT_START",
                            "DONE",
                            "SAFE_STOP",
                            "ERROR",
                        )
                        and execution_idle
                        and self.preview_status != "planning"
                    ),
                    "can_capture_background": bool(
                        camera_status["connected"]
                        and self.state
                        in (
                            "WAIT_START",
                            "DONE",
                            "SAFE_STOP",
                            "ERROR",
                        )
                        and self.preview_status != "planning"
                    ),
                    "can_calibrate": can_calibrate,
                    "can_preview": preview_ready,
                    "can_clear_preview": bool(
                        preview_idle_state
                        and (
                            self.preview_plan is not None
                            or self.preview_status
                            in ("planning", "error", "stale")
                        )
                    ),
                },
                "preview": {
                    "id": self.preview_id,
                    "status": self.preview_status,
                    "active": self.preview_plan is not None,
                    "mode": self.preview_mode,
                    "sample_count": int(preview_sample_count),
                    "required_samples": int(self.preview_required_samples),
                    "source_frame_id": self.preview_source_frame_id,
                    "error": self.preview_error,
                    "age_seconds": (
                        round(float(preview_age), 1)
                        if preview_age is not None
                        else None
                    ),
                    "no_motion": True,
                    "no_serial_tx": True,
                },
                "plan_source": plan_source,
                "plan_error": self.plan_error,
                "plan_attempts": int(self.plan_attempts),
                "verification": self.verification_report,
                "camera": camera_status,
                "vision": vision_status,
                "motion": motion_status,
                "system": dict(self.system_metrics),
                "detections": detections,
                "plan": self._public_plan(display_plan, plan_source),
                "events": list(self.events)[-40:],
                "event_id": int(self.event_id),
                "server_time": datetime.datetime.now().isoformat(),
            }
