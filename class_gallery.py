import contextlib
import logging
import os
import queue
import shutil
import signal
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import gi
import numpy as np

os.environ.setdefault("XDG_RUNTIME_DIR", "/run/user/1000/")
os.environ.setdefault("WAYLAND_DISPLAY", "wayland-1")
os.environ.setdefault("DISPLAY", ":0")
os.environ.setdefault("WF_SPEECH_PROVIDER", "gtts")
os.environ.setdefault("WF_SPEECH_GTTTS_LANG", "en")
os.environ.setdefault("WF_SPEECH_GTTTS_TLD", "com")
os.environ.setdefault("WF_SPEECH_GTTTS_SLOW", "false")

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
gi.require_version("GdkPixbuf", "2.0")
from edge_impulse_linux.image import ImageImpulseRunner
from gi.repository import Gdk, GdkPixbuf, GLib, Gtk, Pango

try:
    from gtts import gTTS  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    gTTS = None

MODEL_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "thingtank-linux-aarch64-qnn-v3.eim",
)
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
ASPECT_RATIO = FRAME_WIDTH / FRAME_HEIGHT

DETECTION_COLORS: Dict[str, Tuple[int, int, int]] = {
    "JCB": (255, 255, 0),
    "Monkey": (0, 255, 0),
    "bat": (128, 0, 128),
    "bicycle": (255, 165, 0),
    "candle": (255, 215, 0),
    "car": (0, 191, 255),
    "chair": (199, 21, 133),
    "comb": (100, 149, 237),
    "elephant": (105, 105, 105),
    "glass": (30, 144, 255),
    "green ball": (46, 139, 87),
    "guitar": (255, 99, 71),
    "helmet": (0, 206, 209),
    "kiwi": (107, 142, 35),
    "minion": (238, 232, 170),
    "octopus": (123, 104, 238),
    "slippers": (188, 143, 143),
    "stool": (210, 105, 30),
    "tiger": (255, 140, 0),
    "tortoise": (0, 128, 128),
}

DETECTION_EMOJIS: Dict[str, str] = {
    "jcb": "🚜",
    "monkey": "🐒",
    "bat": "🦇",
    "bicycle": "🚲",
    "candle": "🕯️",
    "car": "🚗",
    "chair": "🪑",
    "comb": "💇",
    "elephant": "🐘",
    "glass": "🥛",
    "green ball": "🟢",
    "guitar": "🎸",
    "helmet": "⛑️",
    "kiwi": "🥝",
    "minion": "🤖",
    "octopus": "🐙",
    "slippers": "🥿",
    "stool": "🪑",
    "tiger": "🐯",
    "tortoise": "🐢",
}
DEFAULT_DETECTION_EMOJI = "👀"

SPEECH_PROVIDER = os.getenv("WF_SPEECH_PROVIDER", "gtts")
SPEECH_GTTS_LANG = os.getenv("WF_SPEECH_GTTTS_LANG", "en")
SPEECH_GTTS_TLD = os.getenv("WF_SPEECH_GTTTS_TLD", "com")
SPEECH_GTTS_SLOW = os.getenv("WF_SPEECH_GTTTS_SLOW", "").lower() in {"1", "true", "yes"}
SPEECH_AUDIO_BACKEND = os.getenv("WF_SPEECH_AUDIO_BACKEND", "stdout")
SPEECH_ALSA_DEVICE = os.getenv("WF_SPEECH_ALSA_DEVICE")

logger = logging.getLogger(__name__)


def rgb_to_hex(color: Tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*color)


def numpy_to_pixbuf(rgb_frame: np.ndarray) -> GdkPixbuf.Pixbuf:
    if rgb_frame.ndim != 3 or rgb_frame.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape (H, W, 3)")

    height, width, channels = rgb_frame.shape
    stride = width * channels
    pixel_bytes = GLib.Bytes.new(rgb_frame.tobytes())

    return GdkPixbuf.Pixbuf.new_from_bytes(
        pixel_bytes,
        GdkPixbuf.Colorspace.RGB,
        False,
        8,
        width,
        height,
        stride,
    )


def scale_pixbuf(
    pixbuf: GdkPixbuf.Pixbuf,
    target_width: int,
    target_height: int,
    cover: bool = True,
) -> GdkPixbuf.Pixbuf:
    if target_width <= 0 or target_height <= 0:
        return pixbuf

    width = pixbuf.get_width()
    height = pixbuf.get_height()

    if width <= 0 or height <= 0:
        return pixbuf

    if cover:
        scale = max(target_width / width, target_height / height)
    else:
        scale = min(target_width / width, target_height / height)

    if scale <= 0:
        return pixbuf

    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    if new_width == width and new_height == height:
        return pixbuf

    return pixbuf.scale_simple(new_width, new_height, GdkPixbuf.InterpType.BILINEAR)


def overlay_detections(frame_rgb: np.ndarray, boxes: List[dict]) -> np.ndarray:
    if not boxes:
        return frame_rgb

    display_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

    for box in boxes:
        x = int(box.get("x", 0))
        y = int(box.get("y", 0))
        width = int(box.get("width", 0))
        height = int(box.get("height", 0))
        label = box.get("label", "unknown")
        score = float(box.get("value", 0.0)) * 100.0

        color_rgb = DETECTION_COLORS.get(label, (0, 255, 0))
        color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])

        cv2.rectangle(
            display_bgr,
            (x, y),
            (x + width, y + height),
            color_bgr,
            2,
        )

        text = f"{label} {score:.1f}%"
        text_x = x
        text_y = y - 10 if y - 10 > 10 else y + 20

        cv2.putText(
            display_bgr,
            text,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color_bgr,
            1,
            cv2.LINE_AA,
        )

    return cv2.cvtColor(display_bgr, cv2.COLOR_BGR2RGB)


class SpeechClient:
    def __init__(
        self,
        voice: Optional[str] = None,
        speed: Optional[int] = None,
        audio_backend: str = "auto",
        alsa_device: Optional[str] = None,
        max_failures: int = 3,
        provider: str = "espeak_ng",
        gtts_lang: str = "en",
        gtts_tld: str = "com",
        gtts_slow: bool = False,
    ):
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._voice = voice
        self._speed = speed
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="SpeechClient", daemon=True)
        self._audio_backend = audio_backend
        self._aplay_path = shutil.which("aplay")
        self._alsa_devices_to_try: List[str] = (
            [alsa_device]
            if alsa_device
            else [
                "plughw:qcs6490rubikpi3,0",
                "plughw:qcs6490rubikpi3,1",
                "hw:qcs6490rubikpi3,0",
                "hw:qcs6490rubikpi3,1",
                "sysdefault:CARD=qcs6490rubikpi3",
                "sysdefault",
                "default_playback",
                "default",
            ]
        )
        self._aplay_env = self._build_aplay_env()
        self._max_failures = max(1, max_failures)
        self._consecutive_failures = 0
        self._disabled = False
        self._disable_reason: Optional[str] = None
        self._provider = provider.lower()
        self._gtts_lang = gtts_lang
        self._gtts_tld = gtts_tld
        self._gtts_slow = gtts_slow
        self._mp3_player = self._find_mp3_player()

        if self._provider == "gtts":
            if gTTS is None:
                logger.warning(
                    "gTTS provider requested but package 'gtts' is not installed. Falling back to eSpeak-NG."
                )
                self._provider = "espeak_ng"
            elif not self._mp3_player:
                logger.warning(
                    "gTTS provider requested but no MP3 playback command (mpg123, ffplay, cvlc, or mplayer) was found. Falling back to eSpeak-NG."
                )
                self._provider = "espeak_ng"

        self._thread.start()

    def speak(self, text: Optional[str]):
        if not text or self._disabled:
            return
        self._queue.put(str(text))

    def stop(self):
        if self._stop_event.is_set():
            return
        self._stop_event.set()
        self._queue.put(None)
        self._thread.join(timeout=1.0)

    def _run(self):
        while True:
            text = self._queue.get()
            if text is None or self._stop_event.is_set():
                break

            if self._disabled:
                continue

            handled = False
            try:
                handled = self._speak(text)
            except FileNotFoundError:
                logger.error(
                    "espeak-ng command not found. Install it with 'sudo apt install espeak-ng'."
                )
                break
            except Exception:
                logger.exception("Unexpected error invoking text-to-speech.")

            if handled:
                self._consecutive_failures = 0
            else:
                self._consecutive_failures += 1
                if self._consecutive_failures >= self._max_failures:
                    reason = (
                        "Disabling speech after repeated playback failures. "
                        "Check audio output (PulseAudio/ALSA)."
                    )
                    logger.error(reason)
                    self._disable(reason)

            if not handled:
                logger.warning("Unable to play speech for text: %s", text)

        # Drain any remaining messages to unblock producers.
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def _speak(self, text: str) -> bool:
        if self._provider == "gtts":
            if self._speak_via_gtts(text):
                return True
            logger.warning("gTTS playback failed; attempting fallback text-to-speech pipeline.")

        return self._speak_with_espeak(text)

    def _speak_with_espeak(self, text: str) -> bool:
        backend = self._audio_backend.lower()

        if backend == "auto":
            if self._has_pulse() and self._speak_via_espeak(text, "pulse"):
                return True
            if self._aplay_path and self._speak_via_aplay(text):
                return True
            return self._speak_via_espeak(text, "alsa")

        if backend == "pulse":
            return self._speak_via_espeak(text, "pulse")

        if backend == "alsa":
            if self._aplay_path and self._speak_via_aplay(text):
                return True
            return self._speak_via_espeak(text, "alsa")

        if backend == "stdout":
            if not self._aplay_path:
                logger.error("Cannot use stdout backend: 'aplay' command not available.")
                return False
            return self._speak_via_aplay(text)

        logger.warning("Unknown audio backend '%s'; no speech played.", backend)
        return False

    def _speak_via_gtts(self, text: str) -> bool:
        if gTTS is None:
            logger.error("gTTS provider requested but package is not installed.")
            return False

        if not text.strip():
            return False

        if not self._mp3_player:
            logger.error(
                "gTTS playback requested but no MP3 playback command (mpg123, ffplay, cvlc, or mplayer) was found."
            )
            return False

        try:
            tts = gTTS(text=text, lang=self._gtts_lang, tld=self._gtts_tld, slow=self._gtts_slow)
        except Exception:  # pylint: disable=broad-exception-caught
            logger.exception("Failed to synthesize speech via gTTS.")
            return False

        tmp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp_file:
                tmp_path = tmp_file.name
                tts.write_to_fp(tmp_file)
                tmp_file.flush()
        except Exception:  # pylint: disable=broad-exception-caught
            logger.exception("Failed to write gTTS audio stream to a temporary file.")
            if tmp_path:
                with contextlib.suppress(Exception):
                    os.unlink(tmp_path)
            return False

        decoder_cmd = self._build_mp3_decoder_command(tmp_path)
        if decoder_cmd and self._aplay_path:
            if self._play_pcm_stream(decoder_cmd):
                with contextlib.suppress(Exception):
                    os.unlink(tmp_path)
                return True
            logger.error("Failed to play gTTS audio via ALSA pipeline.")

        if self._mp3_player:
            command = [self._mp3_player[0], *self._mp3_player[1:], tmp_path]

            try:
                subprocess.run(
                    command,
                    check=True,
                    env=self._aplay_env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return True
            except subprocess.CalledProcessError as exc:
                logger.error("MP3 playback command failed: %s", exc)
            except FileNotFoundError:
                logger.error("MP3 playback command not found: %s", command[0])
            except Exception:  # pylint: disable=broad-exception-caught
                logger.exception("Unexpected error running MP3 playback command.")
            finally:
                if tmp_path:
                    with contextlib.suppress(Exception):
                        os.unlink(tmp_path)
        else:
            logger.error(
                "No MP3 playback command available for gTTS audio. Install ffmpeg, sox, mpg123, or mplayer."
            )

        if tmp_path:
            with contextlib.suppress(Exception):
                os.unlink(tmp_path)

        return False

    def _play_pcm_stream(self, command: List[str], env: Optional[dict] = None) -> bool:
        if not self._aplay_path:
            logger.error("aplay not found; unable to use ALSA playback.")
            return False

        base_env = self._aplay_env.copy()
        if env:
            base_env.update(env)

        for device in self._alsa_devices_to_try:
            try:
                with subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    env=base_env,
                    stderr=subprocess.DEVNULL,
                ) as espeak_proc:
                    if espeak_proc.stdout is None:
                        logger.error("Failed to capture audio stream from command: %s", command[0])
                        espeak_proc.terminate()
                        return False

                    aplay_cmd = [self._aplay_path, "-q"]
                    if device:
                        aplay_cmd.extend(["-D", device])

                    with subprocess.Popen(
                        aplay_cmd,
                        stdin=espeak_proc.stdout,
                        env=base_env,
                        stderr=subprocess.DEVNULL,
                    ) as aplay_proc:
                        espeak_proc.stdout.close()
                        espeak_proc.wait()
                        aplay_proc.wait()

                        success = espeak_proc.returncode == 0 and aplay_proc.returncode == 0
                        if success:
                            if device != "default":
                                logger.debug("Speech played via ALSA device '%s'.", device)
                            return True

                        logger.error(
                            "Audio pipeline failed for device '%s' (source=%s, aplay=%s)",
                            device,
                            espeak_proc.returncode,
                            aplay_proc.returncode,
                        )

            except FileNotFoundError:
                raise
            except Exception:
                logger.exception(
                    "Failed to route speech audio via ALSA/aplay device '%s'.", device
                )

        logger.warning("All ALSA devices failed for speech playback.")
        return False

    def _speak_via_espeak(self, text: str, output_mode: str) -> bool:
        command = ["espeak-ng"]
        if self._voice:
            command.extend(["-v", self._voice])
        if self._speed:
            command.extend(["-s", str(self._speed)])
        command.append(text)

        try:
            subprocess.run(command, check=True, env=self._espeak_env(output_mode))
            return True
        except subprocess.CalledProcessError as exc:
            logger.error("espeak-ng exited with error: %s", exc)
        except FileNotFoundError:
            raise
        except Exception:
            logger.exception("Unexpected error invoking espeak-ng directly.")

        return False

    def _speak_via_aplay(self, text: str) -> bool:
        command = ["espeak-ng", "--stdout"]
        if self._voice:
            command.extend(["-v", self._voice])
        if self._speed:
            command.extend(["-s", str(self._speed)])
        command.append(text)

        return self._play_pcm_stream(command, env=self._espeak_env("stdout"))

    def _espeak_env(self, output_mode: str) -> dict:
        env = os.environ.copy()
        if "XDG_RUNTIME_DIR" not in env:
            env["XDG_RUNTIME_DIR"] = f"/run/user/{os.getuid()}"  # noqa: PTH109
        env["ESPEAKNG_AUDIO_OUTPUT"] = output_mode

        if output_mode == "pulse":
            runtime_dir = env["XDG_RUNTIME_DIR"]
            env["PULSE_RUNTIME_PATH"] = os.path.join(runtime_dir, "pulse")
        else:
            env.pop("PULSE_RUNTIME_PATH", None)
            env.pop("PULSE_SERVER", None)

        return env

    def _build_aplay_env(self) -> dict:
        env = os.environ.copy()
        env.pop("PULSE_RUNTIME_PATH", None)
        env.pop("PULSE_SERVER", None)
        env.pop("PULSE_LATENCY_MSEC", None)
        temp_runtime = Path(tempfile.gettempdir()) / "wildfinder-pulse-runtime"
        try:
            temp_runtime.mkdir(parents=True, exist_ok=True)
        except Exception:  # pylint: disable=broad-exception-caught
            logger.debug("Unable to create temporary PulseAudio runtime directory.", exc_info=True)
        env["PULSE_RUNTIME_PATH"] = str(temp_runtime)
        env["PULSE_SERVER"] = os.path.join(str(temp_runtime), "native")
        env["XDG_RUNTIME_DIR"] = str(temp_runtime)
        return env

    def _find_mp3_player(self) -> Optional[List[str]]:
        candidates = [
            ("mpg123", ["-q"]),
            ("ffplay", ["-nodisp", "-autoexit", "-loglevel", "warning"]),
            ("cvlc", ["--play-and-exit", "--intf", "dummy"]),
            ("mplayer", ["-really-quiet"]),
        ]

        for binary, args in candidates:
            path = shutil.which(binary)
            if path:
                return [path, *args]

        return None

    def _build_mp3_decoder_command(self, mp3_path: str) -> Optional[List[str]]:
        ffmpeg_path = shutil.which("ffmpeg")
        if ffmpeg_path:
            return [
                ffmpeg_path,
                "-loglevel",
                "error",
                "-i",
                mp3_path,
                "-f",
                "wav",
                "-",
            ]

        sox_path = shutil.which("sox")
        if sox_path:
            return [
                sox_path,
                mp3_path,
                "-t",
                "wav",
                "-",
            ]

        mpg123_path = shutil.which("mpg123")
        if mpg123_path:
            return [
                mpg123_path,
                "-q",
                "-w",
                "-",
                mp3_path,
            ]

        madplay_path = shutil.which("madplay")
        if madplay_path:
            return [
                madplay_path,
                "-q",
                "-o",
                "wave:-",
                mp3_path,
            ]

        return None

    def _disable(self, reason: str):
        self._disabled = True
        self._disable_reason = reason
        self._consecutive_failures = 0
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    @property
    def disable_reason(self) -> Optional[str]:
        return self._disable_reason

    @property
    def is_active(self) -> bool:
        return not self._disabled

    @property
    def provider(self) -> str:
        return self._provider

    def _has_pulse(self) -> bool:
        runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
        if not runtime_dir:
            runtime_dir = f"/run/user/{os.getuid()}"  # noqa: PTH109
        native_socket = os.path.join(runtime_dir, "pulse", "native")
        return os.path.exists(native_socket)


class InferenceWorker(threading.Thread):
    def __init__(
        self,
        runner: ImageImpulseRunner,
        on_result,
        on_error,
        camera_index: int = CAMERA_INDEX,
    ):
        super().__init__(daemon=True)
        self.runner = runner
        self.on_result = on_result
        self.on_error = on_error
        self.camera_index = camera_index
        self._stop_event = threading.Event()
        self._capture = None

    def stop(self):
        self._stop_event.set()

    def run(self):
        self._capture = cv2.VideoCapture(self.camera_index)
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        if not self._capture.isOpened():
            self._notify_error(f"Unable to open camera index {self.camera_index}")
            return

        while not self._stop_event.is_set():
            ret, frame = self._capture.read()
            if not ret:
                continue

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            try:
                features, cropped = self.runner.get_features_from_image_auto_studio_settings(
                    rgb_frame
                )
                result = self.runner.classify(features)
            except Exception as exc:  # pylint: disable=broad-exception-caught
                if self._stop_event.is_set():
                    logger.debug("Inference loop stopped: %s", exc)
                    break
                logger.exception("Inference failed: %s", exc)
                self._notify_error(f"Inference failed: {exc}")
                break

            boxes = result.get("result", {}).get("bounding_boxes", [])
            timing = result.get("timing", {})
            inference_time_ms = float(timing.get("dsp", 0)) + float(
                timing.get("classification", 0)
            )

            display_frame = overlay_detections(cropped, boxes)

            GLib.idle_add(
                self.on_result,
                display_frame,
                boxes,
                inference_time_ms,
                priority=GLib.PRIORITY_DEFAULT,
            )

        self._cleanup()

    def _cleanup(self):
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def _notify_error(self, message: str):
        if self.on_error:
            GLib.idle_add(self.on_error, message, priority=GLib.PRIORITY_DEFAULT)


class DetectionWindow(Gtk.Window):
    def __init__(self):
        super().__init__(title="THINGTANK BOX")
        self.set_default_size(1024, 600)
        self.fullscreen()
        self.set_border_width(12)

        self.runner = None
        self.worker: Optional[InferenceWorker] = None
        self._is_shutting_down = False
        self._latest_frame_pixbuf: Optional[GdkPixbuf.Pixbuf] = None
        self._scaled_frame_cache: Tuple[int, int, Optional[GdkPixbuf.Pixbuf]] = (
            0,
            0,
            None,
        )
        self._last_spoken_message: Optional[str] = None
        self._speech_warning_shown = False
        self._spoken_labels_session: Set[str] = set()
        self.info_panel: Optional[Gtk.Box] = None
        self.big_emoji_label: Optional[Gtk.Label] = None
        self._current_top_label: Optional[str] = None
        self._current_emoji: str = DEFAULT_DETECTION_EMOJI
        self._current_emoji_point_size: Optional[float] = None
        try:
            self.speech_client: Optional[SpeechClient] = SpeechClient(
                speed=160,
                audio_backend=SPEECH_AUDIO_BACKEND,
                alsa_device=SPEECH_ALSA_DEVICE,
                provider=SPEECH_PROVIDER,
                gtts_lang=SPEECH_GTTS_LANG,
                gtts_tld=SPEECH_GTTS_TLD,
                gtts_slow=SPEECH_GTTS_SLOW,
            )
        except Exception:  # pylint: disable=broad-exception-caught
            logger.exception("Failed to initialize speech client.")
            self.speech_client = None
        else:
            if self.speech_client and self.speech_client.provider == "gtts":
                logger.info(
                    "Using gTTS speech provider (lang=%s, tld=%s).",
                    SPEECH_GTTS_LANG,
                    SPEECH_GTTS_TLD,
                )
            elif self.speech_client:
                logger.info(
                    "Using eSpeak-NG speech provider with audio backend '%s'.",
                    SPEECH_AUDIO_BACKEND,
                )

        self._build_ui()
        self.connect("size-allocate", self._on_window_size_allocate)
        self._update_big_emoji(None)
        self._initialize_runner()
        self._start_inference()
        self._install_signal_handlers()

    def _build_ui(self):
        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        root.set_hexpand(True)
        root.set_vexpand(True)
        self.add(root)

        header_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        header_box.set_hexpand(True)
        header_box.set_margin_top(4)
        header_box.set_margin_bottom(4)
        root.pack_start(header_box, False, False, 0)

        title_label = Gtk.Label()
        title_label.set_halign(Gtk.Align.CENTER)
        title_label.set_valign(Gtk.Align.CENTER)
        title_label.set_use_markup(True)
        title_label.set_markup("<span size='26000' weight='bold'>THINGTANK BOX</span>")
        header_box.pack_start(title_label, True, True, 0)

        content = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        content.set_hexpand(True)
        content.set_vexpand(True)
        root.pack_start(content, True, True, 0)

        self.aspect_frame = Gtk.AspectFrame(
            label=None,
            xalign=0.5,
            yalign=0.5,
            ratio=ASPECT_RATIO,
            obey_child=False,
        )
        self.aspect_frame.set_hexpand(True)
        self.aspect_frame.set_vexpand(True)
        content.pack_start(self.aspect_frame, True, True, 0)

        self.video_area = Gtk.DrawingArea()
        self.video_area.set_hexpand(True)
        self.video_area.set_vexpand(True)
        self.video_area.connect("draw", self._on_video_draw)
        self.video_area.connect("size-allocate", self._on_video_size_allocate)
        self.aspect_frame.add(self.video_area)

        info_panel = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=16)
        info_panel.set_size_request(360, -1)
        info_panel.set_margin_top(4)
        info_panel.set_margin_bottom(4)
        info_panel.set_margin_start(4)
        info_panel.set_margin_end(4)
        content.pack_start(info_panel, False, False, 0)
        self.info_panel = info_panel

        self.big_emoji_label = Gtk.Label()
        self.big_emoji_label.set_halign(Gtk.Align.CENTER)
        self.big_emoji_label.set_valign(Gtk.Align.START)
        self.big_emoji_label.set_margin_bottom(12)
        self.big_emoji_label.set_use_markup(False)
        self.big_emoji_label.set_sensitive(False)
        info_panel.pack_start(self.big_emoji_label, False, False, 0)
        self.big_emoji_label.connect("size-allocate", self._on_big_emoji_size_allocate)

        frame_header = Gtk.Label(xalign=0.0)
        frame_header.set_use_markup(True)
        frame_header.set_markup("<span size='20000' weight='bold'>🖼️ Current Frame</span>")
        info_panel.pack_start(frame_header, False, False, 0)

        self.status_label = Gtk.Label(xalign=0.0)
        self.status_label.set_use_markup(True)
        self.status_label.set_line_wrap(True)
        self.status_label.set_markup(
            "<span size='14000'>🤖 Warming up for a wild discovery...</span>"
        )
        info_panel.pack_start(self.status_label, False, False, 0)

        self.inference_time_label = Gtk.Label(xalign=0.0)
        self.inference_time_label.set_use_markup(True)
        info_panel.pack_start(self.inference_time_label, False, False, 0)

        info_panel.pack_start(Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL), False, True, 0)

        detections_header = Gtk.Label(xalign=0.0)
        detections_header.set_use_markup(True)
        detections_header.set_markup("<span size='18000' weight='bold'>🔍 Detections</span>")
        info_panel.pack_start(detections_header, False, False, 0)

        scroller = Gtk.ScrolledWindow()
        scroller.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroller.set_hexpand(True)
        scroller.set_vexpand(True)
        info_panel.pack_start(scroller, True, True, 0)

        self.detections_container = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        scroller.add(self.detections_container)

        self.connect("destroy", self._on_destroy)

    def _initialize_runner(self):
        if not os.path.exists(MODEL_FILE):
            message = f"Model file not found at {MODEL_FILE}"
            escaped = GLib.markup_escape_text(message)
            self.status_label.set_markup(
                f"<span size='14000' color='#b22222'>🧭 {escaped}</span>"
            )
            raise FileNotFoundError(message)

        self.runner = ImageImpulseRunner(MODEL_FILE)

        try:
            self.runner.init()
        except Exception as exc:  # pylint: disable=broad-exception-caught
            message = f"Failed to initialize model: {exc}"
            logger.exception(message)
            escaped = GLib.markup_escape_text(message)
            self.status_label.set_markup(
                f"<span size='14000' color='#b22222'>😿 {escaped}</span>"
            )
            raise

        self.status_label.set_markup(
            "<span size='14000' color='#2e8b57'>🚀 Model ready! Starting camera...</span>"
        )

    def _start_inference(self):
        self.worker = InferenceWorker(
            self.runner,
            on_result=self._on_inference_result,
            on_error=self._on_error,
        )
        self.worker.start()

    def _on_inference_result(self, frame_rgb: np.ndarray, boxes: List[dict], inference_time_ms: float):
        self._latest_frame_pixbuf = numpy_to_pixbuf(frame_rgb)
        self._scaled_frame_cache = (0, 0, None)
        self.video_area.queue_draw()

        self._render_detection_list(boxes)
        self._announce_detections(boxes)

        if inference_time_ms:
            self.inference_time_label.set_markup(
                f"<span size='14000'>⏱️ Inference time: {inference_time_ms:.1f} ms</span>"
            )
        else:
            self.inference_time_label.set_markup("")

        self.status_label.set_markup("<span size='14000' color='#2e8b57'>📷 Camera running.</span>")
        return False

    def _render_detection_list(self, boxes: List[dict]):
        for child in list(self.detections_container.get_children()):
            self.detections_container.remove(child)

        self._update_big_emoji_from_boxes(boxes)

        if not boxes:
            empty_label = Gtk.Label(xalign=0.0)
            empty_label.set_use_markup(True)
            empty_label.set_markup(
                "<span size='16000' weight='bold' color='#808080'>🪄 No detections yet.</span>"
            )
            self.detections_container.pack_start(empty_label, False, False, 0)
        else:
            for idx, box in enumerate(boxes, start=1):
                label_text = box.get("label", "unknown")
                score = float(box.get("value", 0.0)) * 100.0
                width = int(box.get("width", 0))
                height = int(box.get("height", 0))
                x_pos = int(box.get("x", 0))
                y_pos = int(box.get("y", 0))
                color_rgb = DETECTION_COLORS.get(label_text, (0, 255, 0))
                color_hex = rgb_to_hex(color_rgb)
                escaped_label = GLib.markup_escape_text(label_text)
                emoji = self._emoji_for_label(label_text)
                markup = (
                    f"<span size='20000' weight='bold' color='{color_hex}'>{emoji} {idx}. {escaped_label}</span>\n"
                    f"<span size='14000' color='{color_hex}'>{score:.1f}% • {width}x{height} @ ({x_pos}, {y_pos})</span>"
                )
                detection_label = Gtk.Label(xalign=0.0)
                detection_label.set_use_markup(True)
                detection_label.set_markup(markup)
                detection_label.set_justify(Gtk.Justification.LEFT)
                detection_label.set_line_wrap(True)
                self.detections_container.pack_start(detection_label, False, False, 0)

        self.detections_container.show_all()

    def _update_big_emoji_from_boxes(self, boxes: List[dict]):
        if not boxes:
            self._current_top_label = None
            self._update_big_emoji(None)
            return

        top_box = max(boxes, key=lambda box: float(box.get("value", 0.0)))
        label = str(top_box.get("label", "")).strip()
        self._current_top_label = label or None
        if not label:
            self._update_big_emoji(None)
            return
        self._update_big_emoji(label)

    def _emoji_for_label(self, label: Optional[str]) -> str:
        if not label:
            return DEFAULT_DETECTION_EMOJI
        key = str(label).strip().lower()
        if not key:
            return DEFAULT_DETECTION_EMOJI
        return DETECTION_EMOJIS.get(key, DEFAULT_DETECTION_EMOJI)

    def _update_big_emoji(self, label: Optional[str]):
        emoji = self._emoji_for_label(label)
        if emoji != self._current_emoji:
            self._current_emoji = emoji
        self._refresh_big_emoji_display()

    def _refresh_big_emoji_display(self, width: Optional[int] = None, height: Optional[int] = None):
        if not self.big_emoji_label:
            return

        font_size_pts = self._calculate_big_emoji_point_size(width, height)
        size_changed = (
            self._current_emoji_point_size is None
            or abs(self._current_emoji_point_size - font_size_pts) > 1.0
        )

        if size_changed:
            attrs = Pango.AttrList()
            attrs.insert(Pango.attr_family_new("Sans"))
            attrs.insert(Pango.attr_size_new_absolute(int(font_size_pts * Pango.SCALE)))
            self.big_emoji_label.set_attributes(attrs)
            self._current_emoji_point_size = font_size_pts

        if self.big_emoji_label.get_text() != self._current_emoji:
            self.big_emoji_label.set_text(self._current_emoji)

    def _calculate_big_emoji_point_size(
        self, width: Optional[int], height: Optional[int]
    ) -> float:
        if width is None or width <= 0 or height is None or height <= 0:
            if self.big_emoji_label:
                label_width = self.big_emoji_label.get_allocated_width()
                label_height = self.big_emoji_label.get_allocated_height()
                if label_width > 0 and label_height > 0:
                    width = label_width
                    height = label_height

        if width is None or width <= 0 or height is None or height <= 0:
            if self.info_panel:
                panel_width = self.info_panel.get_allocated_width()
                panel_height = self.info_panel.get_allocated_height()
                if panel_width > 0 and panel_height > 0:
                    width = panel_width
                    height = panel_height

        if width is None or width <= 0 or height is None or height <= 0:
            alloc_width = self.get_allocated_width()
            alloc_height = self.get_allocated_height()
            if alloc_width > 0 and alloc_height > 0:
                width = alloc_width
                height = alloc_height
            else:
                current_width, current_height = self.get_size()
                width = width or current_width
                height = height or current_height

        if width is None or width <= 0:
            width = 1
        if height is None or height <= 0:
            height = 1

        min_dim = max(1, min(int(width), int(height)))
        base_size = min_dim * 0.45
        return max(64.0, min(160.0, base_size))

    def _on_big_emoji_size_allocate(self, _widget, allocation):
        self._refresh_big_emoji_display(allocation.width, allocation.height)

    def _on_window_size_allocate(self, _widget, allocation):
        self._refresh_big_emoji_display(allocation.width, allocation.height)

    def _announce_detections(self, boxes: List[dict]):
        if not boxes:
            self._last_spoken_message = None
            self._spoken_labels_session.clear()
            return

        if (
            self.speech_client
            and not self._speech_warning_shown
            and self.speech_client.disable_reason
        ):
            self._speech_warning_shown = True
            reason = GLib.markup_escape_text(self.speech_client.disable_reason)
            logger.warning("Speech disabled: %s", self.speech_client.disable_reason)
            self.status_label.set_markup(
                f"<span size='14000' color='#b8860b'>🔇 Camera running. Speech disabled: {reason}</span>"
            )

        if not self.speech_client or not self.speech_client.is_active:
            return

        candidate_boxes = [
            box
            for box in boxes
            if box.get("label") and box.get("label") not in self._spoken_labels_session
        ]
        if not candidate_boxes:
            return

        top_box = max(candidate_boxes, key=lambda box: float(box.get("value", 0.0)))
        label = top_box.get("label", "unknown")
        score_percent = max(0, int(round(float(top_box.get("value", 0.0)) * 100.0)))

        if score_percent == 0:
            return

        self._spoken_labels_session.add(label)
        emoji = self._emoji_for_label(label)
        message = f"I can see a {label}!"
        self._last_spoken_message = message
        self.speech_client.speak(message)

        if self.speech_client.disable_reason and not self._speech_warning_shown:
            self._speech_warning_shown = True
            reason = GLib.markup_escape_text(self.speech_client.disable_reason)
            logger.warning("Speech disabled: %s", self.speech_client.disable_reason)
            self.status_label.set_markup(
                f"<span size='14000' color='#b8860b'>🔇 Camera running. Speech disabled: {reason}</span>"
            )

    def _on_video_draw(self, widget: Gtk.Widget, cr):
        allocation = widget.get_allocation()
        width = allocation.width
        height = allocation.height

        cr.save()
        cr.set_source_rgb(0.0, 0.0, 0.0)
        cr.rectangle(0, 0, width, height)
        cr.fill()
        cr.restore()

        if not self._latest_frame_pixbuf:
            return False

        cache_width, cache_height, cached_pixbuf = self._scaled_frame_cache
        if (
            cached_pixbuf is None
            or cache_width != width
            or cache_height != height
        ):
            scaled = scale_pixbuf(self._latest_frame_pixbuf, width, height, cover=True)
            self._scaled_frame_cache = (width, height, scaled)
        else:
            scaled = cached_pixbuf

        if scaled:
            x_offset = (width - scaled.get_width()) / 2
            y_offset = (height - scaled.get_height()) / 2
            Gdk.cairo_set_source_pixbuf(cr, scaled, x_offset, y_offset)
            cr.paint()

        return False

    def _on_video_size_allocate(self, widget: Gtk.Widget, _allocation):
        self._scaled_frame_cache = (0, 0, None)
        if self._latest_frame_pixbuf:
            widget.queue_draw()

    def _install_signal_handlers(self):
        for signum in (signal.SIGINT, signal.SIGTERM):
            GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signum, self._handle_unix_signal, signum)

    def _handle_unix_signal(self, signum):
        logger.info("Received signal %s, shutting down.", signum)
        self.safe_quit()
        return True

    def safe_quit(self):
        if self._is_shutting_down:
            return
        self._is_shutting_down = True
        self._shutdown()
        Gtk.main_quit()

    def _on_error(self, message: str):
        escaped = GLib.markup_escape_text(message)
        self.status_label.set_markup(f"<span size='14000' color='#b22222'>⚠️ {escaped}</span>")
        self.inference_time_label.set_markup("")
        self._render_detection_list([])
        self._latest_frame_pixbuf = None
        self._scaled_frame_cache = (0, 0, None)
        self._last_spoken_message = None
        self._spoken_labels_session.clear()
        self.video_area.queue_draw()
        return False

    def _on_destroy(self, *_args):
        self.safe_quit()

    def _shutdown(self):
        if self.worker:
            self.worker.stop()
            self.worker.join(timeout=2.0)
            self.worker = None

        if self.speech_client:
            self.speech_client.stop()
            self.speech_client = None

        if self.runner:
            try:
                self.runner.stop()
            except Exception:  # pylint: disable=broad-exception-caught
                logger.debug("Error stopping runner", exc_info=True)
            self.runner = None


def main():
    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        level=logging.INFO,
        datefmt="%H:%M:%S",
    )

    success, _ = Gtk.init_check()
    if not success:
        raise RuntimeError("GTK could not be initialized. Check display settings.")

    try:
        window = DetectionWindow()
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.error("Failed to create application window: %s", exc)
        return

    window.show_all()
    try:
        Gtk.main()
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received. Exiting application.")
        window.safe_quit()


if __name__ == "__main__":
    main()

