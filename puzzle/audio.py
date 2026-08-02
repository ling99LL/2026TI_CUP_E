"""Best-effort, non-blocking completion sound for the Jetson UI."""

import math
import os
import posixpath
import shutil
import struct
import subprocess
import threading


DEFAULT_SOUND_PATH = "/usr/share/sounds/Yaru/stereo/complete.oga"


class CompletionSound:
    """Play one completion chime per run without blocking the control loop."""

    def __init__(self, config=None, event_callback=None):
        config = config or {}
        self.enabled = bool(config.get("completion_enabled", True))
        self.sound_path = config.get("completion_sound", DEFAULT_SOUND_PATH)
        configured_volume = config.get("completion_volume")
        if configured_volume is None:
            configured_volume = float(config.get("volume_percent", 100)) / 100.0
        self.volume = min(1.0, max(0.0, float(configured_volume)))
        self.pulse_runtime_dir = config.get(
            "pulse_runtime_dir",
            "/run/user/1000",
        )
        self.pulse_sink = str(config.get("pulse_sink", "")).strip()
        self.alsa_device = config.get("alsa_device", "default")
        self.pcm_amplitude = min(
            1.0,
            max(0.0, float(config.get("pcm_amplitude", 0.28))),
        )
        self.timeout_seconds = max(
            1.0,
            float(config.get("timeout_seconds", 5.0)),
        )
        self.sample_rate = max(8000, int(config.get("sample_rate", 24000)))
        self.event_callback = event_callback
        self.lock = threading.Lock()
        self.thread = None
        self.last_run_id = None
        self.last_backend = ""
        self.last_error = ""

    def play_async(self, run_id):
        """Start the chime once for *run_id* and return immediately."""
        if not self.enabled:
            return False
        run_key = str(run_id) if run_id is not None else "default"
        with self.lock:
            if self.last_run_id == run_key:
                return False
            if self.thread is not None and self.thread.is_alive():
                return False
            self.last_run_id = run_key
            self.last_backend = ""
            self.last_error = ""
            self.thread = threading.Thread(
                target=self._play_once,
                name="task-completion-sound",
                daemon=True,
            )
            self.thread.start()
        return True

    def wait(self, timeout=None):
        """Wait for a test/manual playback without changing runtime behavior."""
        with self.lock:
            thread = self.thread
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()

    def _emit(self, level, message, details):
        if self.event_callback is None:
            return
        try:
            self.event_callback(level, message, details)
        except Exception:
            pass

    @staticmethod
    def _error_text(error):
        if error is None:
            return ""
        if isinstance(error, bytes):
            error = error.decode("utf-8", errors="replace")
        return str(error).strip().replace("\n", " ")[:240]

    def _play_once(self):
        errors = []
        ok, error = self._play_gstreamer()
        if ok:
            self._record_success("gstreamer-pulseaudio")
            return
        if error:
            errors.append(error)

        ok, error = self._play_pulse()
        if ok:
            self._record_success("pulseaudio")
            return
        if error:
            errors.append(error)

        ok, error = self._play_alsa()
        if ok:
            self._record_success("alsa")
            return
        if error:
            errors.append(error)

        message = "; ".join(errors) or "no audio backend available"
        with self.lock:
            self.last_error = message
        self._emit(
            "warning",
            "任务完成提示音播放失败",
            {"error": message},
        )

    def _record_success(self, backend):
        with self.lock:
            self.last_backend = backend
            self.last_error = ""
        self._emit(
            "info",
            "任务完成提示音已播放",
            {"backend": backend},
        )

    def _pulse_environment(self):
        pulse_socket = posixpath.join(
            self.pulse_runtime_dir,
            "pulse",
            "native",
        )
        if not os.path.exists(pulse_socket):
            return None, "PulseAudio socket is unavailable"
        environment = os.environ.copy()
        environment["XDG_RUNTIME_DIR"] = self.pulse_runtime_dir
        environment["PULSE_SERVER"] = "unix:{}".format(pulse_socket)
        return environment, ""

    def _play_gstreamer(self):
        """Play compressed audio such as MP3 through the desktop sink."""
        player = shutil.which("gst-play-1.0")
        if not player:
            return False, "gst-play-1.0 is unavailable"
        if not os.path.isfile(self.sound_path):
            return False, "completion sound is missing"
        environment, error = self._pulse_environment()
        if environment is None:
            return False, error
        audio_sink = "pulsesink"
        if self.pulse_sink:
            audio_sink = "{} device={}".format(audio_sink, self.pulse_sink)
        command = [
            player,
            "-q",
            "--no-interactive",
            "--videosink=fakesink",
            "--audiosink={}".format(audio_sink),
            "--volume={:.3f}".format(self.volume),
            os.path.abspath(self.sound_path),
        ]
        try:
            result = subprocess.run(
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=self.timeout_seconds,
                check=False,
                universal_newlines=True,
                env=environment,
            )
        except (OSError, subprocess.SubprocessError) as error:
            return False, "GStreamer: {}".format(self._error_text(error))
        if result.returncode == 0:
            return True, ""
        return False, "GStreamer: {}".format(
            self._error_text(result.stderr) or "exit {}".format(result.returncode)
        )

    def _play_pulse(self):
        player = shutil.which("paplay")
        if not player:
            return False, "paplay is unavailable"
        if not os.path.isfile(self.sound_path):
            return False, "completion sound is missing"
        environment, error = self._pulse_environment()
        if environment is None:
            return False, error
        command = [player]
        if self.pulse_sink:
            command.append("--device={}".format(self.pulse_sink))
        command.append(self.sound_path)
        try:
            result = subprocess.run(
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=self.timeout_seconds,
                check=False,
                universal_newlines=True,
                env=environment,
            )
        except (OSError, subprocess.SubprocessError) as error:
            return False, "PulseAudio: {}".format(self._error_text(error))
        if result.returncode == 0:
            return True, ""
        return False, "PulseAudio: {}".format(
            self._error_text(result.stderr) or "exit {}".format(result.returncode)
        )

    def _play_alsa(self):
        player = shutil.which("aplay")
        if not player:
            return False, "aplay is unavailable"
        command = [
            player,
            "-q",
        ]
        if self.alsa_device:
            command.extend(["-D", self.alsa_device])
        command.extend(
            [
                "-t",
                "raw",
                "-f",
                "S16_LE",
                "-r",
                str(self.sample_rate),
                "-c",
                "1",
            ]
        )
        try:
            result = subprocess.run(
                command,
                input=self._completion_pcm(),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=self.timeout_seconds,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as error:
            return False, "ALSA: {}".format(self._error_text(error))
        if result.returncode == 0:
            return True, ""
        return False, "ALSA: {}".format(
            self._error_text(result.stderr) or "exit {}".format(result.returncode)
        )

    def _completion_pcm(self):
        notes = (
            (659.25, 0.15),
            (783.99, 0.15),
            (987.77, 0.19),
            (1318.51, 0.36),
        )
        silence_samples = int(self.sample_rate * 0.035)
        samples = bytearray()
        for frequency, duration in notes:
            note_samples = max(1, int(self.sample_rate * duration))
            attack_samples = max(1, int(self.sample_rate * 0.012))
            release_samples = max(1, int(self.sample_rate * 0.055))
            for index in range(note_samples):
                attack = min(1.0, index / float(attack_samples))
                release = min(
                    1.0,
                    (note_samples - index) / float(release_samples),
                )
                envelope = min(attack, release)
                value = int(
                    self.pcm_amplitude
                    * 32767.0
                    * envelope
                    * math.sin(
                        2.0
                        * math.pi
                        * frequency
                        * index
                        / float(self.sample_rate)
                    )
                )
                samples.extend(struct.pack("<h", value))
            samples.extend(b"\x00\x00" * silence_samples)
        return bytes(samples)
