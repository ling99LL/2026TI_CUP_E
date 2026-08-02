"""Simulation and guarded serial motion backends."""

import math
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


ATOMIC_PIECE_OPERATIONS = (
    "MOVE_X_ABS",
    "MOVE_Y_ABS",
    "PICK",
    "ROTATE_REL",
    "MOVE_X_ABS",
    "MOVE_Y_ABS",
    "PLACE",
    "ROTATE_ABS",
)


def _finite_float(value, label):
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError("{} must be a number".format(label))
    if not math.isfinite(result):
        raise ValueError("{} must be finite".format(label))
    return result


def vision_to_board_mm(point, paper_long_mm):
    """Convert internal top-left (U, V) coordinates to board (X, Y).

    Vision remains U-right/V-down.  The machine origin is the calibrated
    paper's upper-right corner: X follows the short side downwards and Y
    follows the long side to the left.
    """
    if not isinstance(point, (list, tuple)) or len(point) != 2:
        raise ValueError("vision point must contain U and V")
    vision_u = _finite_float(point[0], "vision U")
    vision_v = _finite_float(point[1], "vision V")
    paper_long = _finite_float(paper_long_mm, "paper long side")
    if paper_long <= 0.0:
        raise ValueError("paper long side must be positive")
    return [vision_v, paper_long - vision_u]


def plan_with_board_coordinates(plan, paper_long_mm):
    """Return a shallow plan copy with copied, board-coordinate steps.

    The vision-owned plan and its steps are never modified.  This matters
    because the same plan is also used by the live renderer in U/V space.
    """
    if not isinstance(plan, dict):
        raise ValueError("plan must be a mapping")
    converted = dict(plan)
    converted_steps = []
    for original_step in plan.get("steps", []):
        step = dict(original_step)
        step["source_board_mm"] = vision_to_board_mm(
            step["source_mm"],
            paper_long_mm,
        )
        step["target_board_mm"] = vision_to_board_mm(
            step["target_mm"],
            paper_long_mm,
        )
        converted_steps.append(step)
    converted["steps"] = converted_steps
    return converted


def build_atomic_actions(plan, paper_long_mm, home_x, home_y):
    """Build the complete v3 action list without mutating the vision plan."""
    board_plan = plan_with_board_coordinates(plan, paper_long_mm)
    actions = []

    def append_action(piece_id, operation, value, step=None):
        action_value = (
            "-"
            if operation in ("PICK", "PLACE")
            else _finite_float(value, operation)
        )
        actions.append(
            {
                "seq": len(actions) + 1,
                "piece_id": int(piece_id),
                "op": operation,
                "value": action_value,
                "step": step,
            }
        )

    for step in board_plan.get("steps", []):
        piece_id = int(step["piece_id"])
        source_x, source_y = step["source_board_mm"]
        target_x, target_y = step["target_board_mm"]
        rotation = _finite_float(step.get("rotation_degrees", 0.0), "rotation")
        append_action(piece_id, "MOVE_X_ABS", source_x, step)
        append_action(piece_id, "MOVE_Y_ABS", source_y, step)
        append_action(piece_id, "PICK", None, step)
        append_action(piece_id, "ROTATE_REL", rotation, step)
        append_action(piece_id, "MOVE_X_ABS", target_x, step)
        append_action(piece_id, "MOVE_Y_ABS", target_y, step)
        append_action(piece_id, "PLACE", None, step)
        # PLACE releases the piece; the following absolute rotation is a
        # plan-level mechanism reset and therefore uses reserved piece_id 0.
        append_action(0, "ROTATE_ABS", 0.0, step)

    append_action(0, "MOVE_X_ABS", home_x)
    append_action(0, "MOVE_Y_ABS", home_y)
    return board_plan, actions


def _format_action_value(action):
    if action["op"] in ("PICK", "PLACE"):
        return "-"
    return "{:.1f}".format(action["value"])


def validate_atomic_action_limits(actions, x_max, y_max, x_min=0.0, y_min=0.0):
    x_minimum = _finite_float(x_min, "X minimum")
    y_minimum = _finite_float(y_min, "Y minimum")
    x_limit = _finite_float(x_max, "X maximum")
    y_limit = _finite_float(y_max, "Y maximum")
    if x_minimum < 0.0 or y_minimum < 0.0:
        raise ValueError("machine travel minimums must not be negative")
    if x_limit <= x_minimum or y_limit <= y_minimum:
        raise ValueError("machine travel maximums must exceed the home minimums")
    for action in actions:
        if action["op"] == "MOVE_X_ABS":
            axis, minimum, limit = "X", x_minimum, x_limit
        elif action["op"] == "MOVE_Y_ABS":
            axis, minimum, limit = "Y", y_minimum, y_limit
        else:
            continue
        value = _finite_float(action["value"], "{} target".format(axis))
        if value < minimum or value > limit:
            raise ValueError(
                "{} target {:.1f} is outside {:.1f}..{:.1f} mm at action {}".format(
                    axis,
                    value,
                    minimum,
                    limit,
                    action["seq"],
                )
            )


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
        self._tx_lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._connected = self.mode == "simulation"
        self._protocol_ready = self.mode == "simulation"
        self._required_controller_capability = str(
            config.get("required_controller_capability", "NO_ACTUATION")
        ).upper()
        self._controller_capability = (
            "SIMULATION" if self.mode == "simulation" else None
        )
        self._last_error = ""
        self._last_rx = 0.0
        self._last_heartbeat = time.monotonic() if self.mode == "simulation" else 0.0
        self._last_tx = 0.0
        self._stm32_state = "SIMULATED" if self.mode == "simulation" else "OFFLINE"
        self._limits = "SAFE"
        self._active_plan_id = None
        self._plan_active = threading.Event()
        self._current_step = 0
        self._home_x = float(config.get("home_x", 1.5))
        self._home_y = float(config.get("home_y", 4.5))
        self._paper_long_mm = float(config.get("paper_long_mm", 297.0))
        self._x_max = float(config.get("x_max", 179.0))
        self._y_max = float(config.get("y_max", 297.0))
        self._current_x = self._home_x
        self._current_y = self._home_y
        self._active_plan_steps = []
        self._heartbeat_event = threading.Event()
        self._keepalive_lock = threading.Lock()
        self._keepalive_stop = None
        self._keepalive_thread = None
        self._keepalive_plan_id = None
        self._last_keepalive_ack = 0.0
        self._keepalive_error = ""

    def _event(self, level, message, details=None):
        if self.event_callback:
            self.event_callback(level, message, details or {})

    def start(self):
        if self.mode != "serial":
            self._connected = True
            self._protocol_ready = True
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

        device = self.config.get("serial_device", "/dev/ttyUSB0")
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
                self._perform_v3_handshake()
                if self._stm32_state == "CONNECTING":
                    self._stm32_state = "PROTOCOL_READY"
                self._event("info", "STM32 serial connected", {"device": candidate})
                return
            except Exception as error:
                errors.append("{}: {}".format(candidate, error))
                self._protocol_ready = False
                self._connected = False
                opened_serial = self._serial
                self._serial = None
                if opened_serial is not None:
                    try:
                        opened_serial.close()
                    except Exception:
                        pass
                if self._reader and self._reader.is_alive():
                    self._reader.join(timeout=0.3)
        self._connected = False
        self._protocol_ready = False
        self._stm32_state = "OFFLINE"
        self._last_error = "; ".join(errors) or "serial device unavailable"
        self._event("warning", self._last_error)

    def _perform_v3_handshake(self):
        protocol_version = int(self.config.get("protocol_version", 3))
        if protocol_version != 3:
            raise RuntimeError(
                "PZ2 protocol version 3 is required, got {}".format(
                    protocol_version
                )
            )
        self._protocol_ready = False
        self._controller_capability = None
        self._last_heartbeat = 0.0
        self._heartbeat_event.clear()
        if not self._send("HELLO", 3):
            raise RuntimeError("HELLO,3 transmission failed")
        acknowledged = self._wait_for(
            ("ACK",),
            float(self.config.get("ack_timeout_seconds", 1.2)),
            fields=("HELLO", 3),
            exact_fields=True,
        )
        if acknowledged is None:
            raise RuntimeError("ACK,HELLO,3 timeout")
        if not self._send("CAPS"):
            raise RuntimeError("CAPS transmission failed")
        capability_frame = self._wait_for(
            ("ACK",),
            float(self.config.get("ack_timeout_seconds", 1.2)),
            fields=("CAPS",),
        )
        if capability_frame is None:
            raise RuntimeError(
                "ACK,CAPS,{} timeout".format(
                    self._required_controller_capability
                )
            )
        capability_fields = capability_frame.get("fields") or []
        if len(capability_fields) != 2:
            raise RuntimeError(
                "invalid CAPS acknowledgement: {}".format(
                    capability_frame.get("raw", capability_fields)
                )
            )
        self._controller_capability = capability_fields[1].upper()
        if self._controller_capability != self._required_controller_capability:
            self._protocol_ready = False
            raise RuntimeError(
                "controller capability mismatch: required {} but received {}".format(
                    self._required_controller_capability,
                    self._controller_capability,
                )
            )
        self._protocol_ready = True
        heartbeat_timeout = float(
            self.config.get("heartbeat_timeout_seconds", 1.5)
        )
        deadline = time.monotonic() + heartbeat_timeout
        while time.monotonic() < deadline:
            if self._stm32_state == "READY" and self._heartbeat_fresh():
                return
            remaining = max(0.0, deadline - time.monotonic())
            self._heartbeat_event.wait(min(0.08, remaining))
            self._heartbeat_event.clear()
        self._protocol_ready = False
        raise RuntimeError("fresh READY heartbeat timeout after HELLO,3")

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
        self._current_x = self._home_x
        self._current_y = self._home_y
        self._active_plan_steps = []
        # Serial physical state is owned by HELLO/HEARTBEAT.  In particular,
        # prepare must never hide FAULT, HOMING, or BUSY behind a local READY.
        if self.mode == "simulation":
            self._stm32_state = "SIMULATED"

    def close(self):
        with self._lifecycle_lock:
            self._stop_event.set()
            plan_was_active = self._plan_active.is_set()
        if plan_was_active:
            self.abort("service stopping")
        else:
            self._abort_event.set()
            self._stop_keepalive()
        if self._reader and self._reader.is_alive():
            self._reader.join(timeout=1.0)
        with self._tx_lock:
            if self._serial is not None:
                try:
                    self._serial.close()
                except Exception:
                    pass
            self._serial = None
        self._connected = self.mode == "simulation"
        self._protocol_ready = self.mode == "simulation"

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
                    self._handle_status_frame(parsed)
                    if parsed["type"] == "HEARTBEAT":
                        continue
                    if self._consume_keepalive_ack(parsed):
                        continue
                    try:
                        self._messages.put_nowait(parsed)
                    except queue.Full:
                        try:
                            self._messages.get_nowait()
                        except queue.Empty:
                            pass
                        self._messages.put_nowait(parsed)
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
            fields = frame.get("fields") or []
            # PZ2 v3 wire format is HEARTBEAT,<uptime_ms>,<state>,... .
            # Keep accepting the short HEARTBEAT,<state> form used by tests and
            # older diagnostic tools, but never mistake the uptime for a state.
            state_index = 1 if len(fields) >= 2 and fields[0].isdigit() else 0
            reported_state = (
                fields[state_index].upper() if len(fields) > state_index else "UNKNOWN"
            )
            self._last_heartbeat = time.monotonic()
            self._stm32_state = reported_state
            if reported_state in ("FAULT", "ERROR", "ESTOP", "LIMIT"):
                self._last_error = "STM32 heartbeat state: {}".format(reported_state)
            elif reported_state == "READY":
                self._last_error = ""
            self._heartbeat_event.set()
        elif frame_type in ("LIMIT", "LIMIT_HIT"):
            self._limits = "TRIGGERED"
        elif frame_type == "ERROR":
            self._stm32_state = "ERROR"
        elif frame_type == "DONE":
            self._stm32_state = "DONE"
        elif frame_type in ("PLACE_DONE", "ACTION_DONE"):
            self._stm32_state = "EXECUTING"

    def _heartbeat_fresh(self):
        if self.mode == "simulation":
            return True
        timeout = float(self.config.get("heartbeat_timeout_seconds", 1.5))
        return bool(
            self._last_heartbeat
            and time.monotonic() - self._last_heartbeat <= timeout
        )

    def _motion_ready(self):
        if self.mode == "simulation":
            return True
        return bool(
            self._connected
            and self._protocol_ready
            and (
                self._controller_capability
                == self._required_controller_capability
            )
            and self._heartbeat_fresh()
            and self._stm32_state == "READY"
            and self._limits == "SAFE"
        )

    def _send(self, frame_type, *fields):
        if self.mode != "serial":
            return True
        try:
            payload = encode_frame(frame_type, *fields)
        except Exception as error:
            self._last_error = str(error)
            return False
        with self._tx_lock:
            if not self._connected or self._serial is None:
                return False
            try:
                self._serial.write(payload)
                self._serial.flush()
                self._last_tx = time.monotonic()
                return True
            except Exception as error:
                self._connected = False
                self._last_error = str(error)
                return False

    def _consume_keepalive_ack(self, frame):
        if frame.get("type") != "ACK":
            return False
        fields = frame.get("fields") or []
        if not fields or fields[0] not in ("KEEPALIVE", "PING"):
            return False
        with self._keepalive_lock:
            if (
                len(fields) == 2
                and self._keepalive_plan_id is not None
                and fields[1] == str(self._keepalive_plan_id)
            ):
                self._last_keepalive_ack = time.monotonic()
        # Keepalive acknowledgements have a dedicated route and must never be
        # consumed by PLAN/ACTION/CONTINUE waits on the command queue.
        return True

    def _keepalive_error_message(self):
        with self._keepalive_lock:
            return self._keepalive_error

    def _keepalive_loop(self, plan_id, stop_event):
        interval = min(
            0.5,
            max(0.01, float(self.config.get("keepalive_interval_seconds", 0.4))),
        )
        configured_ack_timeout = float(
            self.config.get("keepalive_ack_timeout_seconds", 1.2)
        )
        ack_timeout = max(interval * 1.5, min(configured_ack_timeout, 1.2))
        next_send = time.monotonic() + interval
        while not stop_event.is_set() and not self._stop_event.is_set():
            now = time.monotonic()
            with self._keepalive_lock:
                last_ack = self._last_keepalive_ack
            if last_ack and now - last_ack > ack_timeout:
                with self._keepalive_lock:
                    self._keepalive_error = (
                        "KEEPALIVE ACK timeout for plan {}".format(plan_id)
                    )
                self._abort_event.set()
                return
            if now >= next_send:
                if not self._send("KEEPALIVE", plan_id):
                    with self._keepalive_lock:
                        self._keepalive_error = (
                            "KEEPALIVE transmission failed for plan {}".format(
                                plan_id
                            )
                        )
                    self._abort_event.set()
                    return
                next_send = now + interval
            stop_event.wait(max(0.0, min(0.05, next_send - time.monotonic())))

    def _start_keepalive(self, plan_id):
        self._stop_keepalive()
        stop_event = threading.Event()
        with self._keepalive_lock:
            self._keepalive_stop = stop_event
            self._keepalive_plan_id = str(plan_id)
            self._last_keepalive_ack = time.monotonic()
            self._keepalive_error = ""
            thread = threading.Thread(
                target=self._keepalive_loop,
                args=(str(plan_id), stop_event),
                name="puzzle-keepalive",
                daemon=True,
            )
            self._keepalive_thread = thread
        if not self._send("KEEPALIVE", plan_id):
            with self._keepalive_lock:
                self._keepalive_error = (
                    "KEEPALIVE transmission failed for plan {}".format(plan_id)
                )
                self._keepalive_stop = None
                self._keepalive_thread = None
                self._keepalive_plan_id = None
            stop_event.set()
            self._abort_event.set()
            raise RuntimeError(self._keepalive_error_message())
        thread.start()

    def _stop_keepalive(self):
        with self._keepalive_lock:
            stop_event = self._keepalive_stop
            thread = self._keepalive_thread
        if stop_event is not None:
            stop_event.set()
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=1.0)
        with self._keepalive_lock:
            if self._keepalive_thread is thread:
                self._keepalive_stop = None
                self._keepalive_thread = None
                self._keepalive_plan_id = None

    def _wait_for(
        self,
        tokens,
        timeout,
        fields=None,
        exact_fields=False,
        strict_fields=False,
        unexpected_tokens=(),
    ):
        """Wait for a valid frame type and optional field prefix.

        Heartbeats and unrelated acknowledgements are deliberately ignored.
        A matching type with the wrong fields can either be treated as stale
        traffic or, for execution events, as a fatal ordering violation.
        Controller ERROR/LIMIT frames always raise immediately.
        """
        deadline = time.monotonic() + timeout
        expected_types = set(tokens)
        expected_fields = None
        if fields is not None:
            expected_fields = [str(field) for field in fields]
        unexpected_types = set(unexpected_tokens)
        while time.monotonic() < deadline and not self._abort_event.is_set():
            try:
                frame = self._messages.get(timeout=0.08)
            except queue.Empty:
                continue
            frame_type = frame["type"]
            if frame_type in ("ERROR", "LIMIT", "LIMIT_HIT"):
                raise RuntimeError(frame["raw"])
            if frame_type == "HEARTBEAT":
                continue
            if frame_type in unexpected_types:
                raise RuntimeError(
                    "unexpected {} while waiting for {}".format(
                        frame["raw"],
                        "/".join(sorted(expected_types)),
                    )
                )
            if frame_type not in expected_types:
                continue
            fields_match = expected_fields is None
            if expected_fields is not None:
                fields_match = (
                    frame["fields"] == expected_fields
                    if exact_fields
                    else frame["fields"][: len(expected_fields)] == expected_fields
                )
            if fields_match:
                return frame
            if strict_fields:
                raise RuntimeError(
                    "out-of-order {}: expected fields {} but received {}".format(
                        frame_type,
                        expected_fields,
                        frame["fields"],
                    )
                )
        keepalive_error = self._keepalive_error_message()
        if keepalive_error:
            raise RuntimeError(keepalive_error)
        return None

    def _send_and_expect_ack(
        self,
        frame_type,
        fields,
        ack_fields,
        timeout,
        ack_exact=True,
    ):
        retries = int(self.config.get("retry_count", 2))
        for attempt in range(retries + 1):
            if self._abort_event.is_set():
                raise RuntimeError("execution aborted")
            if self._send(frame_type, *fields):
                acknowledged = self._wait_for(
                    ("ACK",),
                    timeout,
                    fields=ack_fields,
                    exact_fields=ack_exact,
                )
                if acknowledged is not None:
                    return acknowledged
            self._event(
                "warning",
                "protocol command retry",
                {"command": frame_type, "attempt": attempt + 1},
            )
        raise RuntimeError("{} ACK timeout".format(frame_type))

    def execute(
        self,
        plan_id,
        plan,
        progress_callback,
        verify_callback=None,
        final_place_callback=None,
    ):
        self._active_plan_id = plan_id
        self._current_step = 0
        if self.mode == "serial" and not self._motion_ready():
            return False, self._last_error or (
                "STM32 is not ready (protocol={}, state={}, limits={})".format(
                    self._protocol_ready,
                    self._stm32_state,
                    self._limits,
                )
            )
        board_plan, actions = build_atomic_actions(
            plan,
            self._paper_long_mm,
            self._home_x,
            self._home_y,
        )
        validate_atomic_action_limits(
            actions, self._x_max, self._y_max, self._home_x, self._home_y
        )
        self._active_plan_steps = board_plan.get("steps", [])
        if self.mode == "simulation":
            return self._execute_simulation(
                board_plan,
                progress_callback,
                final_place_callback,
            )
        return self._execute_serial(
            plan_id,
            board_plan,
            progress_callback,
            verify_callback,
            actions,
            final_place_callback,
        )

    def _execute_simulation(
        self,
        plan,
        progress_callback,
        final_place_callback=None,
    ):
        step_seconds = float(self.config.get("simulation_step_seconds", 0.85))
        self._stm32_state = "SIMULATING"
        steps = plan.get("steps", [])
        for step in steps:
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
            if (
                final_place_callback is not None
                and int(step["order"]) == len(steps)
            ):
                try:
                    final_place_callback(step)
                except Exception as error:
                    self._event(
                        "warning",
                        "final placement callback failed",
                        {"error": str(error)},
                    )
        self._stm32_state = "DONE"
        return True, "simulation complete"

    def _execute_serial(
        self,
        plan_id,
        plan,
        progress_callback,
        verify_callback=None,
        prepared_actions=None,
        final_place_callback=None,
    ):
        if not self._motion_ready():
            return False, self._last_error or (
                "STM32 is not ready (protocol={}, state={}, limits={})".format(
                    self._protocol_ready,
                    self._stm32_state,
                    self._limits,
                )
            )
        ack_timeout = float(self.config.get("ack_timeout_seconds", 1.2))
        command_timeout = float(self.config.get("command_timeout_seconds", 30.0))
        if prepared_actions is None:
            board_plan, actions = build_atomic_actions(
                plan,
                self._paper_long_mm,
                self._home_x,
                self._home_y,
            )
        else:
            board_plan = plan
            actions = prepared_actions
        validate_atomic_action_limits(
            actions, self._x_max, self._y_max, self._home_x, self._home_y
        )
        steps = board_plan.get("steps", [])
        piece_count = len(steps)
        last_place_seq = next(
            (
                int(action["seq"])
                for action in reversed(actions)
                if action["op"] == "PLACE"
            ),
            None,
        )
        self._active_plan_steps = steps
        self._active_plan_id = plan_id

        home_x = "{:.1f}".format(self._home_x)
        home_y = "{:.1f}".format(self._home_y)
        with self._lifecycle_lock:
            if self._stop_event.is_set():
                return False, "service is stopping"
            self._plan_active.set()
        try:
            self._send_and_expect_ack(
                "ORIGIN",
                (
                    home_x,
                    home_y,
                    "{:.1f}".format(self._x_max),
                    "{:.1f}".format(self._y_max),
                ),
                ("ORIGIN", home_x, home_y),
                ack_timeout,
                ack_exact=False,
            )
            self._send_and_expect_ack(
                "PLAN",
                (
                    plan_id,
                    plan.get("mode", "unknown").upper(),
                    piece_count,
                    len(actions),
                ),
                ("PLAN", plan_id),
                ack_timeout,
            )
            for action in actions:
                self._send_and_expect_ack(
                    "ACTION",
                    (
                        plan_id,
                        action["seq"],
                        action["piece_id"],
                        action["op"],
                        _format_action_value(action),
                    ),
                    ("ACTION", plan_id, action["seq"]),
                    ack_timeout,
                )
            self._send_and_expect_ack(
                "COMMIT",
                (plan_id, len(actions)),
                ("COMMIT", plan_id, len(actions)),
                ack_timeout,
            )
            self._start_keepalive(plan_id)

            self._stm32_state = "EXECUTING"
            phase_for_operation = {
                "MOVE_X_ABS": "MOVE_X",
                "MOVE_Y_ABS": "MOVE_Y",
                "PICK": "PICK",
                "ROTATE_REL": "ROTATE",
                "PLACE": "PLACE",
                "ROTATE_ABS": "ROTATE_HOME",
            }
            for action in actions:
                if self._abort_event.is_set():
                    raise RuntimeError("execution aborted")
                step = action.get("step")
                if step is not None:
                    self._current_step = int(step["order"])
                    progress_callback(
                        step,
                        phase_for_operation.get(action["op"], action["op"]),
                    )
                completed = self._wait_for(
                    ("ACTION_DONE",),
                    command_timeout,
                    fields=(
                        plan_id,
                        action["seq"],
                        action["piece_id"],
                        action["op"],
                    ),
                    exact_fields=True,
                    strict_fields=True,
                    unexpected_tokens=("PLACE_DONE", "DONE"),
                )
                if completed is None:
                    raise RuntimeError(
                        "ACTION_DONE timeout at sequence {}".format(action["seq"])
                    )
                if action["op"] == "MOVE_X_ABS":
                    self._current_x = action["value"]
                elif action["op"] == "MOVE_Y_ABS":
                    self._current_y = action["value"]

                if action["op"] != "PLACE":
                    continue
                placed = self._wait_for(
                    ("PLACE_DONE",),
                    command_timeout,
                    fields=(plan_id, action["seq"], action["piece_id"]),
                    exact_fields=True,
                    strict_fields=True,
                    unexpected_tokens=("ACTION_DONE", "DONE"),
                )
                if placed is None:
                    raise RuntimeError(
                        "PLACE_DONE timeout at sequence {}".format(action["seq"])
                    )
                progress_callback(step, "VERIFY")
                if verify_callback is None:
                    verified = bool(
                        self.config.get("allow_unverified_serial_completion", False)
                    )
                    verification_message = "visual verification callback is required"
                else:
                    try:
                        verification = verify_callback(step)
                    except Exception as error:
                        self._stop_keepalive()
                        self._send("STOP", plan_id, "VISION_VERIFY")
                        self._stm32_state = "SAFE_STOP"
                        return False, "visual verification error: {}".format(error)
                    if isinstance(verification, tuple):
                        verified, verification_message = verification
                    else:
                        verified = bool(verification)
                        verification_message = "visual verification failed"
                if not verified:
                    self._stop_keepalive()
                    self._send("STOP", plan_id, "VISION_VERIFY")
                    self._stm32_state = "SAFE_STOP"
                    return False, verification_message
                self._send_and_expect_ack(
                    "CONTINUE",
                    (plan_id, action["seq"]),
                    ("CONTINUE", plan_id, action["seq"]),
                    ack_timeout,
                )
                if (
                    final_place_callback is not None
                    and int(action["seq"]) == last_place_seq
                ):
                    try:
                        final_place_callback(step)
                    except Exception as error:
                        self._event(
                            "warning",
                            "final placement callback failed",
                            {"error": str(error)},
                        )

            finished = self._wait_for(
                ("DONE",),
                command_timeout,
                fields=(plan_id, piece_count),
                exact_fields=True,
                strict_fields=True,
                unexpected_tokens=("ACTION_DONE", "PLACE_DONE"),
            )
            if finished is None:
                raise RuntimeError("DONE timeout")
        except Exception as error:
            self._stop_keepalive()
            self._send("STOP", plan_id, "PROTOCOL_ERROR")
            self._last_error = str(error)
            self._stm32_state = "SAFE_STOP"
            return False, str(error)
        finally:
            self._stop_keepalive()
            with self._lifecycle_lock:
                self._plan_active.clear()

        # A READY heartbeat may race immediately behind DONE.  Never overwrite
        # that fresh READY state with a stale local DONE latch.
        if self._stm32_state == "EXECUTING":
            self._stm32_state = "DONE"
        return True, "motion complete"

    def abort(self, reason="operator stop"):
        self._abort_event.set()
        if self.mode == "serial":
            self._stop_keepalive()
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
                "protocol_ready": bool(self._protocol_ready),
                "protocol_version": 3,
                "controller_capability": self._controller_capability,
                "required_controller_capability": (
                    self._required_controller_capability
                ),
                "heartbeat_fresh": self._heartbeat_fresh(),
                "ready": self._motion_ready(),
                "stm32": self._stm32_state,
                "limits": self._limits,
                "active_plan_id": self._active_plan_id,
                "plan_active": self._plan_active.is_set(),
                "current_step": int(self._current_step),
                "current_x": round(self._current_x, 1),
                "current_y": round(self._current_y, 1),
                "home_x": round(self._home_x, 1),
                "home_y": round(self._home_y, 1),
                "paper_long_mm": round(self._paper_long_mm, 1),
                "x_max": round(self._x_max, 1),
                "y_max": round(self._y_max, 1),
                "plan_steps": [
                    {
                        "order": int(step["order"]),
                        "piece_id": int(step["piece_id"]),
                        "source_board_mm": [
                            round(float(value), 1)
                            for value in step["source_board_mm"]
                        ],
                        "target_board_mm": [
                            round(float(value), 1)
                            for value in step["target_board_mm"]
                        ],
                    }
                    for step in self._active_plan_steps
                ],
                "last_rx_age_ms": (
                    int((time.monotonic() - self._last_rx) * 1000.0)
                    if self._last_rx
                    else None
                ),
                "last_heartbeat_age_ms": (
                    int((time.monotonic() - self._last_heartbeat) * 1000.0)
                    if self._last_heartbeat
                    else None
                ),
                "keepalive_active": bool(
                    self._keepalive_thread
                    and self._keepalive_thread.is_alive()
                ),
                "keepalive_error": self._keepalive_error_message(),
                "error": self._last_error,
            }
