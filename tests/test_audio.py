import subprocess
import unittest
from unittest import mock

from puzzle.audio import CompletionSound


class CompletionSoundTests(unittest.TestCase):
    @staticmethod
    def _player_path(name):
        return "/usr/bin/{}".format(name)

    @mock.patch("puzzle.audio.subprocess.run")
    @mock.patch("puzzle.audio.os.path.exists", return_value=True)
    @mock.patch("puzzle.audio.os.path.isfile", return_value=True)
    @mock.patch("puzzle.audio.shutil.which")
    def test_gstreamer_plays_once_per_run(
        self,
        which,
        _isfile,
        _exists,
        run,
    ):
        which.side_effect = self._player_path
        run.return_value = subprocess.CompletedProcess([], 0, "", "")
        events = []
        sound = CompletionSound(
            {"pulse_sink": "test-output"},
            lambda level, message, details: events.append(
                (level, message, details)
            ),
        )

        self.assertTrue(sound.play_async("run-1"))
        self.assertFalse(sound.play_async("run-1"))
        self.assertTrue(sound.wait(1.0))

        self.assertEqual(run.call_count, 1)
        args, kwargs = run.call_args
        self.assertEqual(args[0][0], "/usr/bin/gst-play-1.0")
        self.assertIn(
            "--audiosink=pulsesink device=test-output",
            args[0],
        )
        self.assertEqual(
            kwargs["env"]["PULSE_SERVER"],
            "unix:/run/user/1000/pulse/native",
        )
        self.assertEqual(sound.last_backend, "gstreamer-pulseaudio")
        self.assertEqual(events[-1][0], "info")

    @mock.patch("puzzle.audio.subprocess.run")
    @mock.patch("puzzle.audio.os.path.exists", return_value=True)
    @mock.patch("puzzle.audio.os.path.isfile", return_value=True)
    @mock.patch("puzzle.audio.shutil.which")
    def test_alsa_fallback_is_nonfatal(
        self,
        which,
        _isfile,
        _exists,
        run,
    ):
        which.side_effect = self._player_path
        run.side_effect = (
            subprocess.CompletedProcess([], 1, "", "gstreamer unavailable"),
            subprocess.CompletedProcess([], 1, "", "pulse unavailable"),
            subprocess.CompletedProcess([], 0, b"", b""),
        )
        events = []
        sound = CompletionSound(
            {"alsa_device": "default"},
            lambda level, message, details: events.append(
                (level, message, details)
            ),
        )

        self.assertTrue(sound.play_async("run-2"))
        self.assertTrue(sound.wait(1.0))

        self.assertEqual(run.call_count, 3)
        args, kwargs = run.call_args_list[2]
        self.assertEqual(args[0][0], "/usr/bin/aplay")
        self.assertIn("default", args[0])
        self.assertIsInstance(kwargs["input"], bytes)
        self.assertGreater(len(kwargs["input"]), 1000)
        self.assertEqual(sound.last_backend, "alsa")
        self.assertEqual(events[-1][0], "info")

    @mock.patch("puzzle.audio.subprocess.run")
    def test_disabled_sound_does_not_start_process(self, run):
        sound = CompletionSound({"completion_enabled": False})
        self.assertFalse(sound.play_async("run-3"))
        self.assertTrue(sound.wait(0.01))
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
