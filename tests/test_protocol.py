import unittest

from puzzle.motion import MotionLink, crc16_ccitt, decode_frame, encode_frame


class ProtocolTests(unittest.TestCase):
    def test_known_crc(self):
        self.assertEqual(crc16_ccitt(b"123456789"), 0x29B1)

    def test_frame_format(self):
        frame = encode_frame("HELLO", 2)
        self.assertTrue(frame.startswith(b"$PZ2,HELLO,2*"))
        self.assertTrue(frame.endswith(b"\r\n"))
        decoded = decode_frame(frame)
        self.assertEqual(decoded["type"], "HELLO")
        self.assertEqual(decoded["fields"], ["2"])

    def test_invalid_crc_is_rejected(self):
        frame = bytearray(encode_frame("ACK", 1))
        frame[-4] = ord("0") if frame[-4] != ord("0") else ord("1")
        self.assertIsNone(decode_frame(bytes(frame)))

    def test_protocol_fields_cannot_inject_frames(self):
        with self.assertRaises(ValueError):
            encode_frame("STOP", "plan", "bad\r\n$PZ2,ACK")

    def test_serial_execution_stops_when_visual_verification_fails(self):
        motion = MotionLink({"mode": "serial"})
        motion._connected = True
        sent = []
        motion._send = lambda frame_type, *fields: (
            sent.append((frame_type, fields)) or True
        )
        motion._wait_for = lambda tokens, timeout: {"type": tokens[0]}
        plan = {
            "mode": "geometry",
            "long_side_mm": 100.0,
            "short_side_mm": 60.0,
            "steps": [
                {
                    "order": 1,
                    "piece_id": 1,
                    "source_mm": [40.0, 60.0],
                    "target_mm": [220.0, 100.0],
                    "rotation_degrees": 90.0,
                }
            ],
        }
        ok, message = motion._execute_serial(
            "plan-1",
            plan,
            lambda step, phase: None,
            lambda step: (False, "vision mismatch"),
        )
        self.assertFalse(ok)
        self.assertEqual(message, "vision mismatch")
        self.assertEqual(sent[-1][0], "STOP")


if __name__ == "__main__":
    unittest.main()
