import copy
import threading
import time
import unittest

from puzzle.motion import (
    ATOMIC_PIECE_OPERATIONS,
    MotionLink,
    build_atomic_actions,
    crc16_ccitt,
    decode_frame,
    encode_frame,
    plan_with_board_coordinates,
    validate_atomic_action_limits,
    vision_to_board_mm,
)


def protocol_frame(frame_type, *fields):
    return decode_frame(encode_frame(frame_type, *fields))


def one_piece_plan():
    return {
        "mode": "fixed",
        "long_side_mm": 100.0,
        "short_side_mm": 60.0,
        "steps": [
            {
                "order": 1,
                "piece_id": 4,
                "source_mm": [40.0, 60.0],
                "target_mm": [220.0, 100.0],
                "rotation_degrees": 90.0,
                "distance_mm": 184.4,
            }
        ],
    }


def serial_motion():
    motion = MotionLink(
        {
            "mode": "serial",
            "paper_long_mm": 297.0,
            "home_x": 1.5,
            "home_y": 4.5,
            "x_max": 179.0,
            "y_max": 297.0,
            "retry_count": 0,
            "ack_timeout_seconds": 0.2,
            "command_timeout_seconds": 0.2,
            "heartbeat_timeout_seconds": 0.2,
            "keepalive_interval_seconds": 0.05,
            "keepalive_ack_timeout_seconds": 0.15,
            "required_controller_capability": "NO_ACTUATION",
        }
    )
    motion._connected = True
    motion._protocol_ready = True
    motion._controller_capability = "NO_ACTUATION"
    motion._stm32_state = "READY"
    motion._last_heartbeat = time.monotonic()
    sent = []
    motion._send = lambda frame_type, *fields: (
        sent.append((frame_type, tuple(str(field) for field in fields))) or True
    )
    return motion, sent


def enqueue_successful_exchange(motion, plan_id="plan-1", include_stale_ack=False):
    _, actions = build_atomic_actions(one_piece_plan(), 297.0, 1.5, 4.5)
    motion._messages.put(protocol_frame("ACK", "ORIGIN", "1.5", "4.5"))
    motion._messages.put(protocol_frame("ACK", "PLAN", plan_id))
    for action in actions:
        if include_stale_ack and action["seq"] == 2:
            motion._messages.put(
                protocol_frame("ACK", "ACTION", plan_id, action["seq"] + 100)
            )
            motion._messages.put(protocol_frame("HEARTBEAT", "READY"))
        motion._messages.put(
            protocol_frame("ACK", "ACTION", plan_id, action["seq"])
        )
    motion._messages.put(
        protocol_frame("ACK", "COMMIT", plan_id, len(actions))
    )
    for action in actions:
        motion._messages.put(
            protocol_frame(
                "ACTION_DONE",
                plan_id,
                action["seq"],
                action["piece_id"],
                action["op"],
            )
        )
        if action["op"] == "PLACE":
            motion._messages.put(
                protocol_frame(
                    "PLACE_DONE",
                    plan_id,
                    action["seq"],
                    action["piece_id"],
                )
            )
            motion._messages.put(
                protocol_frame("ACK", "CONTINUE", plan_id, action["seq"])
            )
    motion._messages.put(protocol_frame("DONE", plan_id, 1))
    return actions


class ProtocolTests(unittest.TestCase):
    def test_known_crc(self):
        self.assertEqual(crc16_ccitt(b"123456789"), 0x29B1)

    def test_frame_format_uses_protocol_version_three(self):
        frame = encode_frame("HELLO", 3)
        self.assertTrue(frame.startswith(b"$PZ2,HELLO,3*"))
        self.assertTrue(frame.endswith(b"\r\n"))
        decoded = decode_frame(frame)
        self.assertEqual(decoded["type"], "HELLO")
        self.assertEqual(decoded["fields"], ["3"])

    def test_invalid_crc_is_rejected(self):
        frame = bytearray(encode_frame("ACK", 1))
        frame[-4] = ord("0") if frame[-4] != ord("0") else ord("1")
        self.assertIsNone(decode_frame(bytes(frame)))

    def test_protocol_fields_cannot_inject_frames(self):
        with self.assertRaises(ValueError):
            encode_frame("STOP", "plan", "bad\r\n$PZ2,ACK")

    def test_right_top_origin_coordinate_conversion(self):
        self.assertEqual(vision_to_board_mm([297.0, 0.0], 297.0), [0.0, 0.0])
        self.assertEqual(vision_to_board_mm([0.0, 0.0], 297.0), [0.0, 297.0])
        self.assertEqual(
            vision_to_board_mm([297.0, 210.0], 297.0),
            [210.0, 0.0],
        )
        self.assertEqual(vision_to_board_mm([40.0, 60.0], 297.0), [60.0, 257.0])

    def test_board_coordinate_plan_is_a_copy(self):
        plan = one_piece_plan()
        original = copy.deepcopy(plan)
        converted = plan_with_board_coordinates(plan, 297.0)
        self.assertEqual(plan, original)
        self.assertIsNot(converted, plan)
        self.assertIsNot(converted["steps"][0], plan["steps"][0])
        self.assertEqual(converted["steps"][0]["source_board_mm"], [60.0, 257.0])
        self.assertEqual(converted["steps"][0]["target_board_mm"], [100.0, 77.0])
        self.assertNotIn("source_board_mm", plan["steps"][0])

    def test_atomic_actions_are_axis_separated_and_end_at_home(self):
        _, actions = build_atomic_actions(one_piece_plan(), 297.0, 1.5, 4.5)
        self.assertEqual(len(actions), 10)
        self.assertEqual(
            tuple(action["op"] for action in actions[:8]),
            ATOMIC_PIECE_OPERATIONS,
        )
        self.assertEqual(
            [action["value"] for action in actions[:8]],
            [60.0, 257.0, "-", 90.0, 100.0, 77.0, "-", 0.0],
        )
        self.assertEqual(
            [(action["piece_id"], action["op"], action["value"]) for action in actions[-2:]],
            [(0, "MOVE_X_ABS", 1.5), (0, "MOVE_Y_ABS", 4.5)],
        )
        self.assertEqual(actions[7]["piece_id"], 0)
        self.assertEqual([action["seq"] for action in actions], list(range(1, 11)))

    def test_home_is_not_added_to_absolute_targets(self):
        _, actions = build_atomic_actions(one_piece_plan(), 297.0, 1.5, 4.5)
        self.assertEqual(actions[0]["value"], 60.0)
        self.assertEqual(actions[1]["value"], 257.0)
        self.assertEqual(actions[4]["value"], 100.0)
        self.assertEqual(actions[5]["value"], 77.0)

    def test_axis_limits_reject_an_out_of_range_absolute_target(self):
        plan = one_piece_plan()
        plan["steps"][0]["source_mm"] = [40.0, 180.0]
        _, actions = build_atomic_actions(plan, 297.0, 1.5, 4.5)
        with self.assertRaisesRegex(ValueError, "X target 180.0"):
            validate_atomic_action_limits(actions, 179.0, 297.0)

    def test_axis_limits_reject_targets_below_mechanical_home(self):
        _, actions = build_atomic_actions(one_piece_plan(), 297.0, 1.5, 4.5)
        actions[0]["value"] = 1.4
        with self.assertRaisesRegex(ValueError, "outside 1.5..179.0"):
            validate_atomic_action_limits(actions, 179.0, 297.0, 1.5, 4.5)

        actions[0]["value"] = 10.0
        actions[1]["value"] = 4.4
        with self.assertRaisesRegex(ValueError, "outside 4.5..297.0"):
            validate_atomic_action_limits(actions, 179.0, 297.0, 1.5, 4.5)

    def test_wait_for_matches_field_prefix_and_ignores_heartbeat(self):
        motion, _ = serial_motion()
        motion._messages.put(protocol_frame("HEARTBEAT", "READY"))
        motion._messages.put(protocol_frame("ACK", "PLAN", "stale-plan"))
        motion._messages.put(protocol_frame("ACK", "PLAN", "plan-1", "READY"))
        result = motion._wait_for(
            ("ACK",),
            0.2,
            fields=("PLAN", "plan-1"),
        )
        self.assertEqual(result["fields"], ["PLAN", "plan-1", "READY"])

    def test_v3_handshake_accepts_required_no_actuation_capability(self):
        motion, sent = serial_motion()
        motion._protocol_ready = False
        motion._messages.put(protocol_frame("ACK", "HELLO", 2))
        motion._messages.put(protocol_frame("ACK", "HELLO", 3))
        motion._messages.put(protocol_frame("ACK", "CAPS", "NO_ACTUATION"))
        heartbeat_thread = threading.Thread(
            target=lambda: (
                time.sleep(0.02),
                motion._handle_status_frame(
                    protocol_frame("HEARTBEAT", 100, "READY")
                ),
            )
        )
        heartbeat_thread.start()
        motion._perform_v3_handshake()
        heartbeat_thread.join(timeout=0.2)
        self.assertTrue(motion._protocol_ready)
        self.assertTrue(motion.status()["heartbeat_fresh"])
        self.assertEqual(
            motion.status()["controller_capability"],
            "NO_ACTUATION",
        )
        self.assertEqual(sent, [("HELLO", ("3",)), ("CAPS", ())])

    def test_actuation_capability_is_rejected(self):
        motion, sent = serial_motion()
        motion._protocol_ready = False
        motion._messages.put(protocol_frame("ACK", "HELLO", 3))
        motion._messages.put(protocol_frame("ACK", "CAPS", "ACTUATION"))
        with self.assertRaisesRegex(
            RuntimeError,
            "required NO_ACTUATION but received ACTUATION",
        ):
            motion._perform_v3_handshake()
        self.assertFalse(motion._protocol_ready)
        self.assertFalse(motion.status()["ready"])
        self.assertEqual(
            motion.status()["controller_capability"],
            "ACTUATION",
        )
        self.assertEqual(sent, [("HELLO", ("3",)), ("CAPS", ())])

    def test_capability_timeout_keeps_protocol_not_ready(self):
        motion, sent = serial_motion()
        motion.config["ack_timeout_seconds"] = 0.02
        motion._protocol_ready = False
        motion._messages.put(protocol_frame("ACK", "HELLO", 3))
        with self.assertRaisesRegex(RuntimeError, "ACK,CAPS,NO_ACTUATION timeout"):
            motion._perform_v3_handshake()
        self.assertFalse(motion.status()["protocol_ready"])
        self.assertFalse(motion.status()["ready"])
        self.assertIsNone(motion.status()["controller_capability"])
        self.assertEqual(sent, [("HELLO", ("3",)), ("CAPS", ())])

    def test_execute_is_blocked_without_v3_handshake(self):
        motion, sent = serial_motion()
        motion._protocol_ready = False
        ok, message = motion.execute(
            "plan-1",
            one_piece_plan(),
            lambda step, phase: None,
            lambda step: (True, "ok"),
        )
        self.assertFalse(ok)
        self.assertIn("not ready", message)
        self.assertEqual(sent, [])

    def test_fault_heartbeat_never_promotes_controller_to_ready(self):
        motion, _ = serial_motion()
        motion._handle_status_frame(protocol_frame("HEARTBEAT", "FAULT"))
        self.assertEqual(motion._stm32_state, "FAULT")
        self.assertFalse(motion.status()["ready"])
        motion.prepare()
        self.assertEqual(motion._stm32_state, "FAULT")
        self.assertFalse(motion.status()["ready"])
        motion._handle_status_frame(protocol_frame("HEARTBEAT", "BUSY"))
        self.assertEqual(motion._stm32_state, "BUSY")

    def test_v3_heartbeat_uses_state_after_uptime(self):
        motion, _ = serial_motion()
        motion._handle_status_frame(
            protocol_frame("HEARTBEAT", 12345, "READY", "-", 0, 15, 45)
        )
        self.assertEqual(motion._stm32_state, "READY")
        self.assertTrue(motion.status()["ready"])

        motion._handle_status_frame(
            protocol_frame("HEARTBEAT", 12845, "FAULT", "plan-1", 4, 100, 200)
        )
        self.assertEqual(motion._stm32_state, "FAULT")
        self.assertFalse(motion.status()["ready"])

    def test_ready_expires_when_heartbeat_becomes_stale(self):
        motion, _ = serial_motion()
        motion.config["heartbeat_timeout_seconds"] = 0.03
        motion._handle_status_frame(protocol_frame("HEARTBEAT", 10, "READY"))
        self.assertTrue(motion.status()["ready"])
        time.sleep(0.05)
        self.assertFalse(motion.status()["heartbeat_fresh"])
        self.assertFalse(motion.status()["ready"])

    def test_done_followed_by_ready_heartbeat_allows_next_run(self):
        motion, _ = serial_motion()
        motion._handle_status_frame(protocol_frame("DONE", "plan-1", 1))
        self.assertEqual(motion._stm32_state, "DONE")
        self.assertFalse(motion.status()["ready"])
        motion._handle_status_frame(
            protocol_frame("HEARTBEAT", 1500, "READY", "-", 0, 15, 45)
        )
        self.assertTrue(motion.status()["ready"])
        motion.prepare()
        self.assertEqual(motion._stm32_state, "READY")
        self.assertTrue(motion.status()["ready"])

    def test_idle_and_done_close_do_not_send_stop(self):
        for state in ("READY", "DONE"):
            motion, sent = serial_motion()
            motion._stm32_state = state
            motion.close()
            self.assertFalse(any(frame[0] == "STOP" for frame in sent))
            self.assertNotEqual(motion._stm32_state, "SAFE_STOP")

    def test_close_sends_stop_when_plan_is_active(self):
        motion, sent = serial_motion()
        motion._active_plan_id = "plan-1"
        motion._plan_active.set()
        motion.close()
        self.assertIn(("STOP", ("plan-1", "SERVICE_STOPPING")), sent)
        self.assertEqual(motion._stm32_state, "SAFE_STOP")

    def test_tx_lock_serializes_concurrent_frames(self):
        class GuardedSerial:
            def __init__(self):
                self.guard = threading.Lock()
                self.active_writers = 0
                self.max_active_writers = 0
                self.payloads = []

            def write(self, payload):
                with self.guard:
                    self.active_writers += 1
                    self.max_active_writers = max(
                        self.max_active_writers,
                        self.active_writers,
                    )
                time.sleep(0.005)
                self.payloads.append(payload)
                with self.guard:
                    self.active_writers -= 1

            def flush(self):
                time.sleep(0.002)

        motion = MotionLink({"mode": "serial"})
        fake_serial = GuardedSerial()
        motion._serial = fake_serial
        motion._connected = True
        results = []
        threads = [
            threading.Thread(
                target=lambda index=index: results.append(
                    motion._send("KEEPALIVE", "plan-{}".format(index))
                )
            )
            for index in range(8)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=0.5)
        self.assertEqual(results, [True] * 8)
        self.assertEqual(fake_serial.max_active_writers, 1)
        self.assertEqual(len(fake_serial.payloads), 8)

    def test_keepalive_is_periodic_and_ack_uses_dedicated_route(self):
        motion, sent = serial_motion()
        motion.config["keepalive_interval_seconds"] = 0.03
        motion.config["keepalive_ack_timeout_seconds"] = 0.09
        send_times = []

        def send_with_ack(frame_type, *fields):
            sent.append((frame_type, tuple(str(field) for field in fields)))
            if frame_type == "KEEPALIVE":
                send_times.append(time.monotonic())
                consumed = motion._consume_keepalive_ack(
                    protocol_frame("ACK", "KEEPALIVE", fields[0])
                )
                self.assertTrue(consumed)
            return True

        motion._send = send_with_ack
        motion._start_keepalive("plan-1")
        time.sleep(0.14)
        motion._stop_keepalive()
        self.assertGreaterEqual(len(send_times), 4)
        self.assertTrue(
            all(
                later - earlier <= 0.06
                for earlier, later in zip(send_times, send_times[1:])
            )
        )
        self.assertFalse(motion._abort_event.is_set())
        self.assertTrue(motion._messages.empty())

    def test_missing_keepalive_ack_aborts_active_execution(self):
        motion, sent = serial_motion()
        motion.config["keepalive_interval_seconds"] = 0.02
        motion.config["keepalive_ack_timeout_seconds"] = 0.06
        motion._abort_event.clear()
        motion._start_keepalive("plan-1")
        self.assertTrue(motion._abort_event.wait(0.25))
        motion._stop_keepalive()
        self.assertIn("KEEPALIVE ACK timeout", motion._keepalive_error_message())
        self.assertGreaterEqual(
            len([frame for frame in sent if frame[0] == "KEEPALIVE"]),
            2,
        )

    def test_wait_for_raises_on_controller_error(self):
        motion, _ = serial_motion()
        motion._messages.put(protocol_frame("ERROR", "BAD_ACTION"))
        with self.assertRaisesRegex(RuntimeError, "BAD_ACTION"):
            motion._wait_for(("ACK",), 0.2, fields=("PLAN", "plan-1"))

    def test_serial_upload_and_execution_use_only_v3_atomic_frames(self):
        motion, sent = serial_motion()
        actions = enqueue_successful_exchange(
            motion,
            include_stale_ack=True,
        )
        progress = []
        verified = []
        final_places = []
        ok, message = motion._execute_serial(
            "plan-1",
            one_piece_plan(),
            lambda step, phase: progress.append((step["piece_id"], phase)),
            lambda step: verified.append(step["piece_id"]) or (True, "ok"),
            final_place_callback=lambda step: final_places.append(step["piece_id"]),
        )
        self.assertTrue(ok, message)
        self.assertEqual(message, "motion complete")
        self.assertEqual(verified, [4])
        self.assertEqual(final_places, [4])
        self.assertEqual(sent[0], ("ORIGIN", ("1.5", "4.5", "179.0", "297.0")))
        self.assertEqual(sent[1], ("PLAN", ("plan-1", "FIXED", "1", "10")))
        action_frames = [frame for frame in sent if frame[0] == "ACTION"]
        self.assertEqual(len(action_frames), len(actions))
        self.assertEqual(
            action_frames[0],
            ("ACTION", ("plan-1", "1", "4", "MOVE_X_ABS", "60.0")),
        )
        self.assertEqual(
            action_frames[1],
            ("ACTION", ("plan-1", "2", "4", "MOVE_Y_ABS", "257.0")),
        )
        self.assertIn(
            ("ACTION", ("plan-1", "3", "4", "PICK", "-")),
            action_frames,
        )
        self.assertIn(
            ("ACTION", ("plan-1", "7", "4", "PLACE", "-")),
            action_frames,
        )
        self.assertEqual(
            action_frames[-2],
            ("ACTION", ("plan-1", "9", "0", "MOVE_X_ABS", "1.5")),
        )
        self.assertEqual(
            action_frames[-1],
            ("ACTION", ("plan-1", "10", "0", "MOVE_Y_ABS", "4.5")),
        )
        self.assertIn(("COMMIT", ("plan-1", "10")), sent)
        commit_index = sent.index(("COMMIT", ("plan-1", "10")))
        keepalive_indices = [
            index for index, frame in enumerate(sent) if frame[0] == "KEEPALIVE"
        ]
        self.assertTrue(keepalive_indices)
        self.assertTrue(all(index > commit_index for index in keepalive_indices))
        self.assertIn(("CONTINUE", ("plan-1", "7")), sent)
        self.assertFalse(any(frame[0] in ("STEP", "END") for frame in sent))
        self.assertEqual(motion.status()["current_x"], 1.5)
        self.assertEqual(motion.status()["current_y"], 4.5)
        self.assertEqual(
            motion.status()["plan_steps"][0]["source_board_mm"],
            [60.0, 257.0],
        )
        self.assertIn((4, "VERIFY"), progress)
        self.assertFalse(motion.status()["plan_active"])
        self.assertFalse(motion.status()["keepalive_active"])

    def test_out_of_order_action_done_stops_execution(self):
        motion, sent = serial_motion()
        _, actions = build_atomic_actions(one_piece_plan(), 297.0, 1.5, 4.5)
        motion._messages.put(protocol_frame("ACK", "ORIGIN", "1.5", "4.5"))
        motion._messages.put(protocol_frame("ACK", "PLAN", "plan-1"))
        for action in actions:
            motion._messages.put(
                protocol_frame("ACK", "ACTION", "plan-1", action["seq"])
            )
        motion._messages.put(protocol_frame("ACK", "COMMIT", "plan-1", 10))
        motion._messages.put(
            protocol_frame("ACTION_DONE", "plan-1", 2, 4, "MOVE_Y_ABS")
        )
        ok, message = motion._execute_serial(
            "plan-1",
            one_piece_plan(),
            lambda step, phase: None,
            lambda step: (True, "ok"),
        )
        self.assertFalse(ok)
        self.assertIn("out-of-order ACTION_DONE", message)
        self.assertEqual(sent[-1][0], "STOP")
        self.assertEqual(sent[-1][1][-1], "PROTOCOL_ERROR")

    def test_controller_error_during_execution_sends_stop(self):
        motion, sent = serial_motion()
        _, actions = build_atomic_actions(one_piece_plan(), 297.0, 1.5, 4.5)
        motion._messages.put(protocol_frame("ACK", "ORIGIN", "1.5", "4.5"))
        motion._messages.put(protocol_frame("ACK", "PLAN", "plan-1"))
        for action in actions:
            motion._messages.put(
                protocol_frame("ACK", "ACTION", "plan-1", action["seq"])
            )
        motion._messages.put(protocol_frame("ACK", "COMMIT", "plan-1", 10))
        motion._messages.put(protocol_frame("ERROR", "AXIS_FAULT"))
        ok, message = motion._execute_serial(
            "plan-1",
            one_piece_plan(),
            lambda step, phase: None,
            lambda step: (True, "ok"),
        )
        self.assertFalse(ok)
        self.assertIn("AXIS_FAULT", message)
        self.assertEqual(sent[-1], ("STOP", ("plan-1", "PROTOCOL_ERROR")))

    def test_serial_execution_stops_when_visual_verification_fails(self):
        motion, sent = serial_motion()
        _, actions = build_atomic_actions(one_piece_plan(), 297.0, 1.5, 4.5)
        motion._messages.put(protocol_frame("ACK", "ORIGIN", "1.5", "4.5"))
        motion._messages.put(protocol_frame("ACK", "PLAN", "plan-1"))
        for action in actions:
            motion._messages.put(
                protocol_frame("ACK", "ACTION", "plan-1", action["seq"])
            )
        motion._messages.put(protocol_frame("ACK", "COMMIT", "plan-1", 10))
        for action in actions[:7]:
            motion._messages.put(
                protocol_frame(
                    "ACTION_DONE",
                    "plan-1",
                    action["seq"],
                    action["piece_id"],
                    action["op"],
                )
            )
        motion._messages.put(protocol_frame("PLACE_DONE", "plan-1", 7, 4))
        final_places = []
        ok, message = motion._execute_serial(
            "plan-1",
            one_piece_plan(),
            lambda step, phase: None,
            lambda step: (False, "vision mismatch"),
            final_place_callback=lambda step: final_places.append(step["piece_id"]),
        )
        self.assertFalse(ok)
        self.assertEqual(message, "vision mismatch")
        self.assertEqual(sent[-1], ("STOP", ("plan-1", "VISION_VERIFY")))
        self.assertFalse(any(frame[0] == "CONTINUE" for frame in sent))
        self.assertEqual(final_places, [])


if __name__ == "__main__":
    unittest.main()
