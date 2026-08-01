#!/usr/bin/env python3
"""Safe PZ2 v3 UART integration test for a PZ2_NO_ACTUATION STM32 build."""

import sys
import time

import serial


DEVICE = "/dev/ttyUSB0"
BAUD = 115200


def crc16_ccitt(payload):
    crc = 0xFFFF
    for byte in payload:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def encode(frame_type, *fields):
    body = ",".join(["PZ2", frame_type] + [str(field) for field in fields])
    return "${}*{:04X}\r\n".format(body, crc16_ccitt(body.encode("ascii"))).encode("ascii")


def decode(raw):
    text = raw.decode("ascii", "strict").strip()
    if not text.startswith("$PZ2,") or "*" not in text:
        raise AssertionError("bad frame envelope: {!r}".format(text))
    body, crc_text = text[1:].rsplit("*", 1)
    if len(crc_text) != 4 or any(char not in "0123456789abcdefABCDEF" for char in crc_text):
        raise AssertionError("bad response CRC text: {!r}".format(text))
    expected = int(crc_text, 16)
    actual = crc16_ccitt(body.encode("ascii"))
    if expected != actual:
        raise AssertionError("bad response CRC: {!r}".format(text))
    fields = body.split(",")
    return {"type": fields[1], "fields": fields[2:], "text": text}


class Link:
    def __init__(self):
        self.serial = serial.Serial(DEVICE, BAUD, timeout=0.10)
        self.serial.reset_input_buffer()
        self.seen = []

    def close(self):
        self.serial.close()

    def send(self, frame_type, *fields):
        payload = encode(frame_type, *fields)
        print("TX", payload.decode("ascii").strip(), flush=True)
        self.serial.write(payload)
        self.serial.flush()

    def send_bad_crc(self, body):
        payload = "${}*0000\r\n".format(body).encode("ascii")
        print("TX", payload.decode("ascii").strip(), flush=True)
        self.serial.write(payload)
        self.serial.flush()

    def receive(self, timeout=2.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            raw = self.serial.readline()
            if not raw:
                continue
            frame = decode(raw)
            self.seen.append(frame)
            print("RX", frame["text"], flush=True)
            return frame
        raise AssertionError("timeout waiting for a frame")

    def expect(self, frame_type, fields=(), timeout=2.0, exact=True):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            frame = self.receive(max(0.05, deadline - time.monotonic()))
            if frame["type"] == "ERROR" and frame_type != "ERROR":
                raise AssertionError("unexpected controller error: {}".format(frame["text"]))
            if frame["type"] != frame_type:
                continue
            expected = list(fields)
            matches = frame["fields"] == expected if exact else frame["fields"][: len(expected)] == expected
            if matches:
                return frame
            raise AssertionError(
                "wrong {} fields: expected {}, received {}".format(
                    frame_type, expected, frame["fields"]
                )
            )
        raise AssertionError("timeout waiting for {} {}".format(frame_type, fields))


def assert_place_barrier_holds(link, duration):
    deadline = time.monotonic() + duration
    while time.monotonic() < deadline:
        try:
            frame = link.receive(deadline - time.monotonic())
        except AssertionError as error:
            if "timeout waiting for a frame" in str(error):
                break
            raise
        if frame["type"] != "HEARTBEAT":
            raise AssertionError("unexpected frame while PLACE barrier held: {}".format(frame))
        if len(frame["fields"]) < 2 or frame["fields"][1] != "WAIT_VISION_CONTINUE":
            raise AssertionError(
                "PLACE barrier heartbeat is not WAIT_VISION_CONTINUE: {}".format(frame)
            )


def main():
    link = Link()
    pid = "diag{:08X}".format(int(time.monotonic() * 1000.0) & 0xFFFFFFFF)
    commit_may_have_been_sent = False
    stopped = False
    actions = [
        (1, 1, "MOVE_X_ABS", "10.0"),
        (2, 1, "MOVE_Y_ABS", "20.0"),
        (3, 1, "PICK", "-"),
        (4, 1, "ROTATE_REL", "90.0"),
        (5, 1, "MOVE_X_ABS", "20.0"),
        (6, 1, "MOVE_Y_ABS", "30.0"),
        (7, 1, "PLACE", "-"),
        (8, 0, "ROTATE_ABS", "0.0"),
        (9, 0, "MOVE_X_ABS", "1.5"),
        (10, 0, "MOVE_Y_ABS", "4.5"),
    ]
    try:
        heartbeat = link.expect("HEARTBEAT", timeout=3.0, exact=False)
        assert len(heartbeat["fields"]) >= 2 and heartbeat["fields"][1] == "READY", heartbeat

        link.send("HELLO", 2)
        link.expect("ERROR", ("-", "0", "VERSION_MISMATCH"))
        link.send("HELLO", 3)
        link.expect("ACK", ("HELLO", "3"))
        link.send("CAPS")
        link.expect("ACK", ("CAPS", "NO_ACTUATION"))

        link.send_bad_crc("PZ2,HELLO,3")
        link.expect("ERROR", ("-", "0", "BAD_CRC"))
        link.send("STEP", pid, 1, "X", 1)
        link.expect("ERROR", (pid, "1", "LEGACY_STEP_DISABLED"))

        link.send("ORIGIN", "1.5", "4.5", "179.0", "297.0")
        link.expect("ACK", ("ORIGIN", "1.5", "4.5"))
        link.send("PLAN", pid, "GEOMETRY", 1, len(actions))
        link.expect("ACK", ("PLAN", pid))

        link.send("ACTION", pid, *actions[1])
        link.expect("ERROR", (pid, "2", "OUT_OF_ORDER"))
        link.send("ACTION", pid, *actions[0])
        link.expect("ACK", ("ACTION", pid, "1"))
        link.send("ACTION", pid, *actions[0])
        link.expect("ACK", ("ACTION", pid, "1"))
        link.send("ACTION", pid, 1, 1, "MOVE_X_ABS", "11.0")
        link.expect("ERROR", (pid, "1", "DUPLICATE_CONFLICT"))
        for action in actions[1:]:
            link.send("ACTION", pid, *action)
            link.expect("ACK", ("ACTION", pid, str(action[0])))

        commit_may_have_been_sent = True
        link.send("COMMIT", pid, len(actions))
        link.expect("ACK", ("COMMIT", pid, str(len(actions))))

        for action in actions[:7]:
            link.expect(
                "ACTION_DONE",
                (pid, str(action[0]), str(action[1]), action[2]),
                timeout=4.0,
            )
        link.expect("PLACE_DONE", (pid, "7", "1"), timeout=2.0)

        assert_place_barrier_holds(link, 0.7)

        link.send("KEEPALIVE", pid)
        link.expect("ACK", ("KEEPALIVE", pid))
        assert_place_barrier_holds(link, 0.9)

        link.send("CONTINUE", pid, 7)
        link.expect("ACK", ("CONTINUE", pid, "7"))
        for action in actions[7:]:
            link.expect(
                "ACTION_DONE",
                (pid, str(action[0]), str(action[1]), action[2]),
                timeout=4.0,
            )
        link.expect("DONE", (pid, "1"), timeout=2.0)

        link.send("STOP", pid, "TEST_COMPLETE")
        link.expect("STOPPED", (pid, "0", "TEST_COMPLETE"))
        stopped = True
        stopped_heartbeat = link.expect("HEARTBEAT", timeout=2.0, exact=False)
        assert stopped_heartbeat["fields"][1] == "ESTOP", stopped_heartbeat
        print("RESULT PASS: PZ2 v3 bidirectional protocol; no actuation; STOP latched", flush=True)
        return 0
    finally:
        if commit_may_have_been_sent and not stopped:
            try:
                link.send("STOP", pid, "DIAGNOSTIC_ABORT")
                time.sleep(0.15)
            except Exception:
                pass
        link.close()


if __name__ == "__main__":
    sys.exit(main())
