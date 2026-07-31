import unittest

from puzzle.motion import crc16_ccitt, decode_frame, encode_frame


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


if __name__ == "__main__":
    unittest.main()
