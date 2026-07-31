"""Simulation and guarded serial motion backends."""

import queue
import re
import threading
import time

try:
    import serial
except ImportError:  # pragma: no cover - reported through capabilities
    serial = None


def crc16_ccitt(payload):
    crc = 0xFFFF
    for byte in payload:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def encode_frame(frame_type, *fields):
    frame_type = str(frame_type).upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9_]{0,23}", frame_type):
        raise ValueError("invalid protocol frame type")
    safe_fields = []
    for field in fields:
        text = str(field)
        if not re.fullmatch(r"[A-Za-z0-9_.:+-]{1,64}", text):
            raise ValueError("invalid protocol field")
        safe_fields.append(text)
    body = "PZ2,{}".format(frame_type)
    if safe_fields:
        body += "," + ",".join(safe_fields)
    checksum = crc16_ccitt(body.encode("ascii"))
    return "${}*{:04X}\r\n".format(body, checksum).encode("ascii")


def decode_frame(payload):
    try:
        text = (
            payload.decode("ascii", errors="strict")
            if isinstance(payload, bytes)
            else str(payload)
        ).strip()
    except (UnicodeDecodeError, ValueError):
        return None
    if not text.startswith("$") or "*" not in text:
        return None
    body, checksum_text = text[1:].rsplit("*", 1)
    if not re.fullmatch(r"[0-9A-Fa-f]{4}", checksum_text):
        return None
    try:
        expected = int(checksum_text, 16)
        actual = crc16_ccitt(body.encode("ascii"))
    except (UnicodeEncodeError, ValueError):
        return None
    if expected != actual:
        return None
    parts = body.split(",")
    if len(parts) < 2 or parts[0] != "PZ2":
        return None
    frame_type = parts[1].upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9_]{0,23}", frame_type):
        return None
    if any(
        not re.fullmatch(r"[A-Za-z0-9_.:+-]{1,64}", field)
        for field in parts[2:]
    ):
        return None
    return {
        "type": frame_type,
        "fields": parts[2:],
        "raw": text,
    }


def _reason_code(reason):
    code = re.sub(r"[^A-Z0-9_]+", "_", str(reason).upper()).strip("_")
    return code[:24] or "STOP"


class MotionLink:
    def __init__(self, config, event_callback=None):
        self.config = config
        self.event_callback = event_callback
        self.mode = str(config.get("mode", "simulation")).lower()
        self._serial = None
        self._reader = None
        self._stop_event = threading.Event()
        self._abort_event = threading.Event()
        self._messages = queue.Queue(maxsize=128)
        self._lock = threading.Lock()
        self._connected = self.mode == "simulation"
        self._last_error = ""
        self._last_rx = 0.0
        self._last_tx = 0.0
        self._stm32_state = "SIMULATED" if self.mode == "simulation" else "OFFLINE"
        self._limits = "SAFE"
        self._active_plan_id = None
        self._current_step = 0

    def _event(self, level, message, details=None):
        if self.event_callback:
            self.event_callback(level, message, details or {})

    def start(self):
        if self.mode != "serial":
            self._connected = True
            return
        if self.config.get("require_calibration_for_serial", True) and not self.config.get(
            "calibration_valid",
            False,
        ):
            self._last_error = "serial motion blocked: calibration is not valid"
            self._connected = False
            self._stm32_state = "BLOCKED"
            self._event("error", self._last_error)
            return
        if serial is None:
            self._last_error = "pyserial is not installed"
            self._connected = False
            self._event("error", self._last_error)
            return

        device = self.config.get("serial_device", "/dev/puzzle-stm32")
        fallback = self.config.get("serial_fallback_device")
        errors = []
        for candidate in (device, fallback):
            if not candidate:
                continue
            try:
                self._serial = serial.Serial(
                    candidate,
                    int(self.config.get("baudrate", 115200)),
                    timeout=0.10,
                    write_timeout=0.50,
                )
                self._connected = True
                self._stm32_state = "CONNECTING"
                self._last_error = ""
                self._reader = threading.Thread(
                    target=self._reader_loop,
                    name="puzzle-serial",
                    daemon=True,
                )
                self._reader.start()
                self._send("HELLO", int(self.config.get("protocol_version", 2)))
                self._event("info", "STM32 serial connected", {"device": candidate})
                return
            except Exception as error:
                errors.append("{}: {}".format(candidate, error))
        self._connected = False
        self._stm32_state = "OFFLINE"
        self._last_error = "; ".join(errors) or "serial device unavailable"
        self._event("warning", self._last_error)

    def prepare(self):
        """Arm a new run before its execution thread can be created."""
        self._abort_event.clear()
        while True:
            try:
                self._messages.get_nowait()
            except queue.Empty:
                break
        self._active_plan_id = None
        self._current_step = 0
        self._stm32_state = (
            "SIMULATED" if self.mode == "simulation" else "READY"
        )

    def close(self):
        self._stop_event.set()
        self.abort("service stopping")
        if self._reader and self._reader.is_alive():
            self._reader.join(timeout=1.0)
        if self._serial is not None:
            try:
                self._serial.close()
            except Exception:
                pass
        self._serial = None
        self._connected = self.mode == "simulation"

    def _reader_loop(self):
        while not self._stop_event.is_set() and self._serial is not None:
            try:
                line = self._serial.readline()
                if not line:
                    continue
                decoded = line.decode("ascii", errors="replace").strip()
                self._last_rx = time.monotonic()
                parsed = decode_frame(decoded)
                if parsed is not None:
                    try:
                        self._messages.put_nowait(parsed)
                    except queue.Full:
                        try:
                            self._messages.get_nowait()
                        except queue.Empty:
                            pass
                        self._messages.put_nowait(parsed)
                    self._handle_status_frame(parsed)
                elif decoded:
                    self._event(
                        "warning",
                        "discarded invalid serial frame",
                    )
            except Exception as error:
                self._connected = False
                self._stm32_state = "ERROR"
                self._last_error = str(error)
                self._event("error", "serial read failed", {"error": str(error)})
                break

    def _handle_status_frame(self, frame):
        frame_type = frame["type"]
        if frame_type == "HEARTBEAT":
            self._stm32_state = "READY"
        elif frame_type in ("LIMIT", "LIMIT_HIT"):
            self._limits = "TRIGGERED"
        elif frame_type == "ERROR":
            self._stm32_state = "ERROR"
        elif frame_type in ("DONE", "ACK", "PLACE_DONE", "STEP_DONE"):
            self._stm32_state = "EXECUTING"

    def _send(self, frame_type, *fields):
        if self.mode != "serial":
            return True
        if not self._connected or self._serial is None:
            return False
        try:
            payload = encode_frame(frame_type, *fields)
            self._serial.write(payload)
            self._serial.flush()
            self._last_tx = time.monotonic()
            return True
        except Exception as error:
            self._connected = False
            self._last_error = str(error)
            return False

    def _wait_for(self, tokens, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not self._abort_event.is_set():
            try:
                frame = self._messages.get(timeout=0.08)
            except queue.Empty:
                continue
            frame_type = frame["type"]
            if frame_type in set(tokens):
                return frame
            if frame_type in ("ERROR", "LIMIT", "LIMIT_HIT"):
                raise RuntimeError(frame["raw"])
        return None

    def execute(
        self,
        plan_id,
        plan,
        progress_callback,
        verify_callback=None,
    ):
        self._active_plan_id = plan_id
        self._current_step = 0
        if self.mode == "simulation":
            return self._execute_simulation(plan, progress_callback)
        return self._execute_serial(
            plan_id,
            plan,
            progress_callback,
            verify_callback,
        )

    def _execute_simulation(self, plan, progress_callback):
        step_seconds = float(self.config.get("simulation_step_seconds", 0.85))
        self._stm32_state = "SIMULATING"
        for step in plan.get("steps", []):
            if self._abort_event.is_set():
                self._stm32_state = "SAFE_STOP"
                return False, "execution aborted"
            self._current_step = int(step["order"])
            progress_callback(step, "PICK")
            if self._abort_event.wait(step_seconds * 0.35):
                return False, "execution aborted"
            progress_callback(step, "MOVE")
            if self._abort_event.wait(step_seconds * 0.40):
                return False, "execution aborted"
            progress_callback(step, "PLACE")
            if self._abort_event.wait(step_seconds * 0.25):
                return False, "execution aborted"
            progress_callback(step, "VERIFY")
        self._stm32_state = "DONE"
        return True, "simulation complete"

    def _execute_serial(
        self,
        plan_id,
        plan,
        progress_callback,
        verify_callback=None,
    ):
        if not self._connected:
            return False, self._last_error or "STM32 is offline"
        timeout = float(self.config.get("ack_timeout_seconds", 1.2))
        retries = int(self.config.get("retry_count", 2))
        steps = plan.get("steps", [])
        if not self._send(
            "PLAN",
            plan_id,
            plan.get("mode", "unknown").upper(),
            len(steps),
            "{:.1f}".format(plan.get("long_side_mm", 0.0)),
            "{:.1f}".format(plan.get("short_side_mm", 0.0)),
        ):
            return False, "PLAN transmission failed"
        if not self._wait_for(("ACK",), timeout):
            return False, "PLAN ACK timeout"

        self._stm32_state = "EXECUTING"
        for step in steps:
            if self._abort_event.is_set():
                return False, "execution aborted"
            self._current_step = int(step["order"])
            delivered = False
            for attempt in range(retries + 1):
                progress_callback(step, "SEND")
                delivered = self._send(
                    "STEP",
                    plan_id,
                    step["order"],
                    step["piece_id"],
                    "{:.1f}".format(step["source_mm"][0]),
                    "{:.1f}".format(step["source_mm"][1]),
                    "{:.1f}".format(step["target_mm"][0]),
                    "{:.1f}".format(step["target_mm"][1]),
                    "{:+.1f}".format(step["rotation_degrees"]),
                )
                if delivered and self._wait_for(("PLACE_DONE", "STEP_DONE"), timeout):
                    break
                delivered = False
                self._event(
                    "warning",
                    "motion step retry",
                    {"step": step["order"], "attempt": attempt + 1},
                )
            if not delivered:
                self._send("STOP", plan_id, "ACK_TIMEOUT")
                return False, "step {} ACK timeout".format(step["order"])
            progress_callback(step, "VERIFY")
            if verify_callback is not None:
                verification = verify_callback(step)
                if isinstance(verification, tuple):
                    verified, verification_message = verification
                else:
                    verified = bool(verification)
                    verification_message = "visual verification failed"
                if not verified:
                    self._send("STOP", plan_id, "VISION_VERIFY")
                    return False, verification_message
        self._send("END", plan_id, len(steps))
        self._stm32_state = "DONE"
        return True, "motion complete"

    def abort(self, reason="operator stop"):
        self._abort_event.set()
        if self.mode == "serial":
            self._send(
                "STOP",
                self._active_plan_id or "-",
                _reason_code(reason),
            )
        self._stm32_state = "SAFE_STOP"

    def status(self):
        with self._lock:
            return {
                "mode": self.mode,
                "connected": bool(self._connected),
                "stm32": self._stm32_state,
                "limits": self._limits,
                "active_plan_id": self._active_plan_id,
                "current_step": int(self._current_step),
                "last_rx_age_ms": (
                    int((time.monotonic() - self._last_rx) * 1000.0)
                    if self._last_rx
                    else None
                ),
                "error": self._last_error,
            }
