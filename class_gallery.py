import contextlib
import logging
import os
import queue
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import wave
import weakref
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

import cv2
import gi
import numpy as np

try:
    import sounddevice as sd
except ImportError:  # pragma: no cover - optional dependency
    sd = None  # type: ignore[assignment]

try:
    from pywhispercpp.model import Model as WhisperModel  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    WhisperModel = None  # type: ignore[assignment]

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
SPEECH_INPUT_ALSA_DEVICE = os.getenv("WF_SPEECH_INPUT_ALSA_DEVICE")
WHISPER_MODEL_PATH = os.getenv("WF_WHISPER_MODEL_PATH")
WHISPER_MODEL_ID = os.getenv("WF_WHISPER_MODEL_ID", "base.en")
PRONUNCIATION_PROMPT_WAIT_SECONDS = float(os.getenv("WF_PRONUNCIATION_WAIT_SECONDS", "1"))
PRONUNCIATION_RECORD_SECONDS = float(os.getenv("WF_PRONUNCIATION_RECORD_SECONDS", "4"))
PRONUNCIATION_SAMPLE_RATE = int(os.getenv("WF_PRONUNCIATION_SAMPLE_RATE", "16000"))
PRONUNCIATION_CHANNELS = int(os.getenv("WF_PRONUNCIATION_CHANNELS", "1"))
MAX_PRONUNCIATION_ATTEMPTS = max(0, int(os.getenv("WF_PRONUNCIATION_MAX_ATTEMPTS", "0")))
VISIBILITY_GRACE_PERIOD = float(os.getenv("WF_VISIBILITY_GRACE_SECONDS", "1.5"))
PRONUNCIATION_RETRY_COOLDOWN = float(os.getenv("WF_PRONUNCIATION_RETRY_COOLDOWN", "3.0"))
SPEECH_PROMPT_IDLE_TIMEOUT = float(os.getenv("WF_SPEECH_PROMPT_IDLE_TIMEOUT", "8.0"))
MAX_DISCOVERY_ENTRIES = max(10, int(os.getenv("WF_DISCOVERY_MAX_ENTRIES", "10")))

DEFAULT_AUDIO_OUTPUT_DEVICE_CANDIDATES: List[str] = [
    "plughw:qcs6490rubikpi3,0",
    "plughw:qcs6490rubikpi3,1",
    "hw:qcs6490rubikpi3,0",
    "hw:qcs6490rubikpi3,1",
    "sysdefault:CARD=qcs6490rubikpi3",
    "sysdefault",
    "default_playback",
    "default",
]

DEFAULT_AUDIO_INPUT_DEVICE_CANDIDATES: List[Optional[str]] = [
    SPEECH_INPUT_ALSA_DEVICE,
    "plughw:qcs6490rubikpi3,0",
    "plughw:qcs6490rubikpi3,1",
    "hw:qcs6490rubikpi3,0",
    "hw:qcs6490rubikpi3,1",
    "sysdefault:CARD=qcs6490rubikpi3",
    "sysdefault",
    "default",
    None,
]

logger = logging.getLogger(__name__)


class GtkLogHandler(logging.Handler):
    def __init__(self, window: "DetectionWindow"):
        super().__init__()
        self._window_ref = weakref.ref(window)

    def emit(self, record: logging.LogRecord):
        window = self._window_ref()
        if window is None:
            return
        try:
            message = self.format(record)
        except Exception:  # pylint: disable=broad-exception-caught
            logging.getLogger(__name__).exception("Failed to format log record for UI handler.")
            return
        GLib.idle_add(window._append_log_message, message, priority=GLib.PRIORITY_DEFAULT)


@dataclass
class AudioRecording:
    data: np.ndarray
    sample_rate: int


class AudioRecorder:
    def __init__(
        self,
        sample_rate: int,
        channels: int,
        device_candidates: Optional[List[Optional[str]]] = None,
    ):
        self._sample_rate = max(1, sample_rate)
        self._channels = max(1, channels)
        self._arecord_path = shutil.which("arecord")
        self._device_candidates = self._prepare_device_candidates(
            device_candidates or DEFAULT_AUDIO_INPUT_DEVICE_CANDIDATES
        )

    @staticmethod
    def _prepare_device_candidates(
        candidates: List[Optional[str]],
    ) -> List[Optional[str]]:
        prepared: List[Optional[str]] = []
        seen: Set[Optional[str]] = set()
        for candidate in candidates:
            if candidate is None:
                normalized = None
            else:
                normalized = candidate.strip()
                if not normalized:
                    normalized = None
            if normalized in seen:
                continue
            seen.add(normalized)
            prepared.append(normalized)
        if None not in seen:
            prepared.append(None)
        return prepared

    @property
    def is_available(self) -> bool:
        return sd is not None or self._arecord_path is not None

    def record(self, duration: float) -> Optional[AudioRecording]:
        if duration <= 0:
            logger.warning("AudioRecorder.record invoked with non-positive duration: %s", duration)
            return None

        if sd is not None:
            logger.debug(
                "Recording audio via sounddevice (duration=%.2fs sample_rate=%s channels=%s)",
                duration,
                self._sample_rate,
                self._channels,
            )
            recording = self._record_with_sounddevice(duration)
            if recording is not None:
                return recording
            logger.debug("Falling back to arecord after sounddevice failure.")

        if self._arecord_path:
            logger.debug(
                "Recording audio via arecord fallback (duration=%.2fs sample_rate=%s channels=%s)",
                duration,
                self._sample_rate,
                self._channels,
            )
            return self._record_with_arecord(duration)

        logger.error("No audio recording backend available (sounddevice or arecord missing).")
        return None

    def _record_with_sounddevice(self, duration: float) -> Optional[AudioRecording]:
        frames = max(1, int(round(duration * self._sample_rate)))
        try:
            audio = sd.rec(
                frames,
                samplerate=self._sample_rate,
                channels=self._channels,
                dtype="float32",
            )
            sd.wait()
        except Exception:  # pylint: disable=broad-exception-caught
            logger.exception("Audio recording via sounddevice failed.")
            return None

        if audio is None:
            logger.error("sounddevice.rec returned None audio buffer.")
            return None

        audio_array = np.asarray(audio, dtype=np.float32)
        audio_flat = np.ascontiguousarray(audio_array.reshape(-1))
        logger.debug("sounddevice capture successful (frames=%s).", audio_flat.size)
        return AudioRecording(data=audio_flat, sample_rate=self._sample_rate)

    def _record_with_arecord(self, duration: float) -> Optional[AudioRecording]:
        for device in self._device_candidates:
            tmp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            tmp_path = tmp_file.name
            tmp_file.close()

            command = [
                self._arecord_path,
                "-q",
                "-d",
                f"{duration:.2f}",
                "-f",
                "S16_LE",
                "-r",
                str(self._sample_rate),
                "-c",
                str(self._channels),
            ]
            if device:
                command.extend(["-D", device])
            command.append(tmp_path)

            try:
                subprocess.run(
                    command,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                recording = self._load_wav(tmp_path)
                if recording is not None:
                    return recording
            except subprocess.CalledProcessError as exc:
                logger.debug(
                    "arecord failed for device '%s': %s",
                    device or "default",
                    exc,
                )
            except FileNotFoundError:
                logger.error("arecord binary not found while attempting audio capture.")
                break
            except Exception:  # pylint: disable=broad-exception-caught
                logger.exception("Unexpected error while recording audio via arecord.")
            finally:
                with contextlib.suppress(Exception):
                    os.unlink(tmp_path)

        logger.error("Unable to capture audio via arecord for any configured device.")
        return None

    def _load_wav(self, path: str) -> Optional[AudioRecording]:
        try:
            with wave.open(path, "rb") as wav_file:
                sample_width = wav_file.getsampwidth()
                sample_rate = wav_file.getframerate()
                channels = wav_file.getnchannels()
                frames = wav_file.readframes(wav_file.getnframes())
        except Exception:  # pylint: disable=broad-exception-caught
            logger.exception("Failed to read WAV audio from %s", path)
            return None

        if sample_width != 2:
            logger.error("Unsupported WAV sample width (%s bytes). Expected 16-bit audio.", sample_width)
            return None

        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            try:
                audio = audio.reshape((-1, channels)).mean(axis=1)
            except Exception:  # pylint: disable=broad-exception-caught
                logger.exception("Failed to convert multi-channel audio to mono.")
                return None

        audio = np.ascontiguousarray(audio)
        return AudioRecording(data=audio, sample_rate=sample_rate)


class SpeechRecognitionClient:
    def __init__(self, model_path: Optional[str], model_id: str):
        self._model_path = model_path
        self._model_id = model_id
        self._model: Optional["WhisperModel"] = None
        self._lock = threading.Lock()

    @property
    def is_available(self) -> bool:
        return WhisperModel is not None

    def ensure_model_loaded(self) -> bool:
        if not self.is_available:
            logger.warning("pywhispercpp is not installed; speech recognition disabled.")
            return False

        with self._lock:
            if self._model is not None:
                return True

            model_source: Optional[str]
            if self._model_path:
                if not os.path.exists(self._model_path):
                    logger.error(
                        "Whisper.cpp model file not found at '%s'. Set WF_WHISPER_MODEL_PATH to a valid ggml file.",
                        self._model_path,
                    )
                    return False
                model_source = self._model_path
            else:
                model_source = self._model_id

            try:
                logger.info("Loading Whisper.cpp model from '%s'.", model_source)
                self._model = WhisperModel(
                    model_source,  # type: ignore[arg-type]
                    print_progress=False,
                    print_realtime=False,
                )
            except Exception:  # pylint: disable=broad-exception-caught
                logger.exception("Failed to load Whisper.cpp model '%s'.", model_source)
                self._model = None
                return False

        return True

    def transcribe(self, recording: AudioRecording) -> Optional[str]:
        if recording is None or recording.data.size == 0:
            logger.warning("SpeechRecognitionClient.transcribe received empty recording.")
            return None

        if not self.ensure_model_loaded():
            return None

        model = self._model
        if model is None:
            return None

        audio = np.ascontiguousarray(recording.data.astype(np.float32))
        logger.debug(
            "Transcribing audio (samples=%s, duration=%.2fs).",
            audio.size,
            audio.size / float(recording.sample_rate),
        )
        start_time = time.monotonic()

        try:
            segments = model.transcribe(audio)
        except Exception:  # pylint: disable=broad-exception-caught
            logger.exception("Whisper.cpp transcription failed.")
            return None

        elapsed = time.monotonic() - start_time
        if isinstance(segments, str):
            text = segments.strip()
            logger.debug("Whisper transcription completed in %.2fs: %s", elapsed, text)
            return text

        try:
            texts = [getattr(segment, "text", "").strip() for segment in segments]
        except TypeError:
            logger.warning("Unexpected transcription result type: %s", type(segments).__name__)
            return None

        combined = " ".join(filter(None, texts))
        if not combined:
            logger.warning("Whisper.cpp transcription returned no text.")
            return None

        logger.debug("Whisper transcription completed in %.2fs: %s", elapsed, combined)
        return combined


def rgb_to_hex(color: Tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*color)


def ensure_legible_rgb(color: Tuple[int, int, int]) -> Tuple[int, int, int]:
    r, g, b = color
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    if luminance < 110.0:
        boost = 0.6
        r = min(255, int(r + (255 - r) * boost))
        g = min(255, int(g + (255 - g) * boost))
        b = min(255, int(b + (255 - b) * boost))
    return (r, g, b)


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
        self._speaking_event = threading.Event()
        candidate_outputs: List[str] = []
        if alsa_device:
            candidate_outputs.append(alsa_device)
        candidate_outputs.extend(DEFAULT_AUDIO_OUTPUT_DEVICE_CANDIDATES)
        seen_outputs: Set[str] = set()
        self._alsa_devices_to_try = []
        for candidate in candidate_outputs:
            normalized = candidate.strip()
            if not normalized or normalized in seen_outputs:
                continue
            seen_outputs.add(normalized)
            self._alsa_devices_to_try.append(normalized)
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
                self._speaking_event.clear()
                break

            if self._disabled:
                self._speaking_event.clear()
                continue

            handled = False
            self._speaking_event.set()
            try:
                handled = self._speak(text)
            except FileNotFoundError:
                logger.error(
                    "espeak-ng command not found. Install it with 'sudo apt install espeak-ng'."
                )
                break
            except Exception:
                logger.exception("Unexpected error invoking text-to-speech.")
            finally:
                self._speaking_event.clear()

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

    def wait_until_idle(self, timeout: Optional[float] = None) -> bool:
        if not self._thread.is_alive():
            return True

        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        while True:
            if self._queue.empty() and not self._speaking_event.is_set():
                return True
            if deadline is not None and time.monotonic() >= deadline:
                return False
            time.sleep(0.05)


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
        self._completed_pronunciation_labels: Set[str] = set()
        self._pronunciation_thread: Optional[threading.Thread] = None
        self._pronunciation_cancel_event: Optional[threading.Event] = None
        self._active_pronunciation_label: Optional[str] = None
        self._label_last_seen: Dict[str, float] = {}
        self._label_cooldown_until: Dict[str, float] = {}
        self._pronunciation_in_progress = False
        self._pronunciation_feedback: Dict[str, Dict[str, Any]] = {}
        self._boxes_lock = threading.Lock()
        self._latest_boxes: List[dict] = []
        self.audio_recorder = AudioRecorder(
            sample_rate=PRONUNCIATION_SAMPLE_RATE,
            channels=PRONUNCIATION_CHANNELS,
            device_candidates=DEFAULT_AUDIO_INPUT_DEVICE_CANDIDATES,
        )
        self.info_panel: Optional[Gtk.Box] = None
        self.big_emoji_label: Optional[Gtk.Label] = None
        self._current_top_label: Optional[str] = None
        self._current_emoji: str = DEFAULT_DETECTION_EMOJI
        self._current_emoji_point_size: Optional[float] = None
        self.log_buffer: Optional[Gtk.TextBuffer] = None
        self.log_view: Optional[Gtk.TextView] = None
        self.log_recent_label: Optional[Gtk.Label] = None
        self.discovery_summary_label: Optional[Gtk.Label] = None
        history_capacity = max(MAX_DISCOVERY_ENTRIES, 10) * 2
        self._discovery_history: Deque[Dict[str, Any]] = deque(maxlen=history_capacity)
        self._log_buffer_max_lines: int = 500
        self._ui_log_handler: Optional[GtkLogHandler] = None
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

        try:
            self.speech_recognizer: Optional[SpeechRecognitionClient] = SpeechRecognitionClient(
                model_path=WHISPER_MODEL_PATH,
                model_id=WHISPER_MODEL_ID,
            )
        except Exception:  # pylint: disable=broad-exception-caught
            logger.exception("Failed to initialize speech recognition client.")
            self.speech_recognizer = None

        if not self.audio_recorder.is_available:
            logger.warning("Audio recording backend unavailable; pronunciation exercises disabled.")
        if not (self.speech_recognizer and self.speech_recognizer.is_available):
            logger.warning("Whisper.cpp speech recognition unavailable; pronunciation exercises disabled.")

        self._build_ui()
        self.connect("size-allocate", self._on_window_size_allocate)
        self._update_big_emoji(None)
        self._install_ui_log_handler()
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
        title_label.set_markup("<span size='26000' weight='bold'>ThingTank Box</span>")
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

        info_panel = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=16)
        info_panel.set_size_request(520, -1)
        info_panel.set_margin_top(4)
        info_panel.set_margin_bottom(4)
        info_panel.set_margin_start(4)
        info_panel.set_margin_end(4)
        content.pack_start(info_panel, False, False, 0)
        self.info_panel_container = info_panel

        live_panel = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=16)
        live_panel.set_hexpand(True)
        live_panel.set_vexpand(True)
        info_panel.pack_start(live_panel, True, True, 0)
        self.info_panel = live_panel

        self.big_emoji_label = Gtk.Label()
        self.big_emoji_label.set_halign(Gtk.Align.CENTER)
        self.big_emoji_label.set_valign(Gtk.Align.START)
        self.big_emoji_label.set_margin_bottom(12)
        self.big_emoji_label.set_use_markup(False)
        self.big_emoji_label.set_sensitive(False)
        live_panel.pack_start(self.big_emoji_label, False, False, 0)
        self.big_emoji_label.connect("size-allocate", self._on_big_emoji_size_allocate)

        frame_header = Gtk.Label(xalign=0.0)
        frame_header.set_use_markup(True)
        frame_header.set_markup("<span size='20000' weight='bold'>🖼️ Live View</span>")
        live_panel.pack_start(frame_header, False, False, 0)

        self.status_label = Gtk.Label(xalign=0.0)
        self.status_label.set_use_markup(True)
        self.status_label.set_line_wrap(True)
        self.status_label.set_markup(
            "<span size='14000'>🤖 Warming up for a new adventure...</span>"
        )
        live_panel.pack_start(self.status_label, False, False, 0)

        self.inference_time_label = Gtk.Label(xalign=0.0)
        self.inference_time_label.set_use_markup(True)
        live_panel.pack_start(self.inference_time_label, False, False, 0)

        separator = Gtk.Separator(orientation=Gtk.Orientation.VERTICAL)
        separator.set_hexpand(False)
        separator.set_vexpand(True)
        info_panel.pack_start(separator, False, True, 0)

        discoveries_panel = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        discoveries_panel.set_hexpand(True)
        discoveries_panel.set_vexpand(True)
        info_panel.pack_start(discoveries_panel, True, True, 0)

        detections_header = Gtk.Label(xalign=0.0)
        detections_header.set_use_markup(True)
        detections_header.set_markup("<span size='18000' weight='bold'>🔍 Discoveries</span>")
        discoveries_panel.pack_start(detections_header, False, False, 0)

        summary_label = Gtk.Label(xalign=0.0)
        summary_label.set_use_markup(True)
        summary_label.set_line_wrap(True)
        summary_label.set_line_wrap_mode(Pango.WrapMode.WORD_CHAR)
        summary_label.set_max_width_chars(32)
        summary_label.set_margin_top(2)
        summary_label.set_markup(
            "<span size='14000' color='#555555'>Tip: Hold an item steady in front of the camera so we can discover it together.</span>"
        )
        discoveries_panel.pack_start(summary_label, False, False, 0)
        self.discovery_summary_label = summary_label

        discoveries_split = Gtk.Paned(orientation=Gtk.Orientation.VERTICAL)
        discoveries_split.set_hexpand(True)
        discoveries_split.set_vexpand(True)
        discoveries_split.set_wide_handle(False)
        discoveries_split.set_margin_top(0)
        discoveries_split.set_margin_bottom(0)
        discoveries_panel.pack_start(discoveries_split, True, True, 0)

        scroller = Gtk.ScrolledWindow()
        scroller.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroller.set_hexpand(True)
        scroller.set_vexpand(True)
        discoveries_split.add1(scroller)

        discoveries_list = Gtk.ListBox()
        discoveries_list.set_selection_mode(Gtk.SelectionMode.NONE)
        discoveries_list.set_hexpand(True)
        discoveries_list.set_vexpand(True)
        discoveries_list.set_activate_on_single_click(False)
        discoveries_list.set_valign(Gtk.Align.START)
        placeholder = Gtk.Label(xalign=0.0)
        placeholder.set_use_markup(True)
        placeholder.set_markup(
            "<span size='16000' weight='bold' color='#808080'>🪄 Nothing spotted yet—hold something up!</span>"
        )
        placeholder.set_line_wrap(True)
        placeholder.set_line_wrap_mode(Pango.WrapMode.WORD_CHAR)
        placeholder.set_max_width_chars(32)
        discoveries_list.set_placeholder(placeholder)
        scroller.add(discoveries_list)
        self.detections_list = discoveries_list

        log_panel = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        log_panel.set_hexpand(True)
        log_panel.set_vexpand(True)

        log_header = Gtk.Label(xalign=0.0)
        log_header.set_use_markup(True)
        log_header.set_markup("<span size='16000' weight='bold'>📝 Activity Log</span>")
        log_panel.pack_start(log_header, False, False, 0)

        log_scroller = Gtk.ScrolledWindow()
        log_scroller.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        log_scroller.set_hexpand(True)
        log_scroller.set_vexpand(True)
        log_panel.pack_start(log_scroller, True, True, 0)

        self.log_buffer = Gtk.TextBuffer()
        log_view = Gtk.TextView.new_with_buffer(self.log_buffer)
        log_view.set_editable(False)
        log_view.set_cursor_visible(False)
        log_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        log_view.set_left_margin(6)
        log_view.set_right_margin(6)
        log_view.set_pixels_above_lines(1)
        log_view.set_pixels_below_lines(1)
        log_view.set_monospace(False)
        log_scroller.add(log_view)
        self.log_view = log_view

        recent_label = Gtk.Label(xalign=0.0)
        recent_label.set_use_markup(True)
        recent_label.set_line_wrap(True)
        recent_label.set_line_wrap_mode(Pango.WrapMode.WORD_CHAR)
        recent_label.set_max_width_chars(40)
        recent_label.set_markup(
            "<span size='12000' color='#777777'>Recent activity will appear here.</span>"
        )
        log_panel.pack_start(recent_label, False, False, 0)
        self.log_recent_label = recent_label

        discoveries_split.add2(log_panel)
        discoveries_split.set_position(280)

        self.connect("destroy", self._on_destroy)

    def _install_ui_log_handler(self):
        if self._ui_log_handler is not None:
            return
        handler = GtkLogHandler(self)
        handler.setLevel(logging.INFO)
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
        )
        logging.getLogger().addHandler(handler)
        self._ui_log_handler = handler

    def _append_log_message(self, message: str):
        if not self.log_buffer:
            return False

        end_iter = self.log_buffer.get_end_iter()
        self.log_buffer.insert(end_iter, message + "\n")

        if self._log_buffer_max_lines > 0:
            line_count = self.log_buffer.get_line_count()
            excess = line_count - self._log_buffer_max_lines
            if excess > 0:
                start_iter = self.log_buffer.get_start_iter()
                trim_iter = self.log_buffer.get_iter_at_line(excess)
                self.log_buffer.delete(start_iter, trim_iter)

        if self.log_view:
            end_iter = self.log_buffer.get_end_iter()
            self.log_view.scroll_to_iter(end_iter, 0.0, False, 0.0, 0.0)

        if self.log_recent_label:
            bounds = self.log_buffer.get_bounds()
            full_text = self.log_buffer.get_text(bounds[0], bounds[1], False)
            lines = [line.strip() for line in full_text.splitlines() if line.strip()]
            if lines:
                recent_lines = lines[-2:]
                bullet_lines = [
                    f"• {GLib.markup_escape_text(line)}" for line in recent_lines
                ]
                markup = "<span size='12000' color='#333333'>{}</span>".format(
                    "\n".join(bullet_lines)
                )
            else:
                markup = "<span size='12000' color='#777777'>Recent activity will appear here.</span>"
            self.log_recent_label.set_markup(markup)

        return False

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
        with self._boxes_lock:
            self._latest_boxes = [dict(box) for box in boxes]
        self._update_label_last_seen(boxes)
        self._prune_tracked_labels()

        self._latest_frame_pixbuf = numpy_to_pixbuf(frame_rgb)
        self._scaled_frame_cache = (0, 0, None)
        self.video_area.queue_draw()

        self._render_detection_list(boxes)
        self._announce_detections(boxes)

        if inference_time_ms:
            self.inference_time_label.set_markup(
                f"<span size='14000'>⏱️ Response time: {inference_time_ms:.1f} ms</span>"
            )
        else:
            self.inference_time_label.set_markup("")

        self.status_label.set_markup("<span size='14000' color='#2e8b57'>📷 Ready for the next discovery.</span>")
        return False

    def _render_detection_list(self, boxes: List[dict]):
        if not self.detections_list:
            return

        logger.debug(
            "Rendering detection list (boxes=%s history=%s feedback=%s)",
            len(boxes),
            len(self._discovery_history),
            len(self._pronunciation_feedback),
        )

        for row in list(self.detections_list.get_children()):
            self.detections_list.remove(row)

        display_items: Dict[str, Dict[str, Any]] = {}
        ordered_keys: List[str] = []

        # Current frame detections take priority.
        for idx, box in enumerate(boxes, start=1):
            label_text = box.get("label", "unknown")
            normalized_label_text = self._normalize_label(label_text)
            display_items[normalized_label_text] = {
                "label": label_text,
                "score": float(box.get("value", 0.0)) * 100.0,
                "order": idx,
                "last_seen": time.monotonic(),
            }
            ordered_keys.append(normalized_label_text)

        # Persistent discovery history for context.
        for entry in list(self._discovery_history):
            normalized = entry.get("normalized") or ""
            if not normalized:
                continue
            if normalized in display_items:
                existing = display_items[normalized]
                if not existing.get("label"):
                    existing["label"] = entry.get("label")
                if existing.get("score") in (None, 0.0):
                    existing["score"] = entry.get("score")
                existing["last_seen"] = entry.get("last_seen", existing.get("last_seen"))
                continue
            display_items[normalized] = {
                "label": entry.get("label"),
                "score": entry.get("score"),
                "order": len(ordered_keys) + 1,
                "last_seen": entry.get("last_seen"),
            }
            ordered_keys.append(normalized)

        for normalized_label_text, feedback in sorted(
            self._pronunciation_feedback.items(), key=lambda item: item[1].get("updated", 0.0), reverse=True
        ):
            if normalized_label_text not in display_items:
                label_text = feedback.get("label") or normalized_label_text.title()
                display_items[normalized_label_text] = {
                    "label": label_text,
                    "score": None,
                    "order": len(ordered_keys) + 1,
                    "last_seen": feedback.get("updated", time.monotonic()),
                }
                ordered_keys.append(normalized_label_text)

        if not display_items:
            empty_row = Gtk.ListBoxRow()
            empty_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
            empty_box.set_border_width(4)
            empty_label = Gtk.Label(xalign=0.0)
            empty_label.set_use_markup(True)
            empty_label.set_markup(
                "<span size='16000' weight='bold' color='#808080'>🪄 Nothing spotted yet—hold something up!</span>"
            )
            empty_label.set_line_wrap(True)
            empty_label.set_line_wrap_mode(Pango.WrapMode.WORD_CHAR)
            empty_box.pack_start(empty_label, False, False, 0)
            empty_row.add(empty_box)
            self.detections_list.add(empty_row)
            self._update_discovery_summary([])
        else:
            # Sort by recency, favouring current frame entries.
            def sort_key(key: str):
                item = display_items.get(key, {})
                return (
                    0 if key in ordered_keys[: len(boxes)] else 1,
                    -float(item.get("last_seen") or 0.0),
                )

            unique_keys = list(dict.fromkeys(ordered_keys))
            sorted_keys = sorted(unique_keys, key=sort_key)
            recent_keys = sorted_keys[:MAX_DISCOVERY_ENTRIES]
            if not recent_keys:
                self.detections_list.show_all()
                self._update_discovery_summary([])
                return

            logger.debug("Discovery entries being displayed: %s", recent_keys)

            for normalized_label_text in recent_keys:
                entry = display_items.get(normalized_label_text, {})
                label_text = entry.get("label") or normalized_label_text.title()
                score = entry.get("score")
                raw_color_rgb = DETECTION_COLORS.get(label_text, (0, 255, 0))
                color_rgb = ensure_legible_rgb(raw_color_rgb)
                color_hex = rgb_to_hex(color_rgb)
                escaped_label = GLib.markup_escape_text(label_text)
                emoji = self._emoji_for_label(label_text)
                emoji_markup = f"<span foreground='{color_hex}'>{emoji}</span>"
                header = f"<span size='19500' weight='bold'>{emoji_markup} {escaped_label}</span>"
                if score is not None:
                    subline = f"<span size='12500' foreground='{color_hex}'>Confidence {score:.0f}%</span>"
                else:
                    subline = "<span size='12500' foreground='#555555'>Awaiting detection in view…</span>"
                markup = f"{header}\n{subline}"

                row = Gtk.ListBoxRow()
                row.set_selectable(False)
                container = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
                container.set_border_width(6)
                container.set_hexpand(True)

                detection_label = Gtk.Label(xalign=0.0)
                detection_label.set_use_markup(True)
                detection_label.set_markup(markup)
                detection_label.set_justify(Gtk.Justification.LEFT)
                detection_label.set_line_wrap(True)
                detection_label.set_line_wrap_mode(Pango.WrapMode.WORD_CHAR)
                detection_label.set_max_width_chars(32)
                detection_label.set_yalign(0.0)
                detection_label.set_hexpand(True)
                container.pack_start(detection_label, False, False, 0)

                feedback = self._pronunciation_feedback.get(normalized_label_text)
                if feedback:
                    status = feedback.get("status")
                    recognized = feedback.get("recognized") or ""
                    escaped_label = GLib.markup_escape_text(label_text)
                    if status == "success":
                        message_color = "#2e8b57"
                        message_markup = (
                            f"✅ Nice! Heard \"{escaped_label}\"."
                            if escaped_label
                            else "✅ Nice job! Sounded perfect."
                        )
                    elif status == "retry":
                        message_color = "#b36b00"
                        if escaped_label:
                            message_markup = (
                                f"🔁 Heard \"{escaped_label}\". Hold it up and try again."
                            )
                        else:
                            message_markup = "🔁 Let's show it again and try once more."
                    elif status == "lost":
                        message_color = "#cd853f"
                        message_markup = "👀 Show it again so we can continue."
                    elif status == "error":
                        message_color = "#b22222"
                        message_markup = "⚠️ Something went wrong. Let's try again."
                    elif status == "listening":
                        message_color = color_hex
                        message_markup = "🎙️ Listening…"
                    elif status == "prompt":
                        message_color = color_hex
                        message_markup = "👂 Getting ready to listen…"
                    else:
                        message_color = color_hex
                        message_markup = ""

                    if message_markup:
                        feedback_label = Gtk.Label(xalign=0.0)
                        feedback_label.set_use_markup(True)
                        feedback_label.set_markup(
                            f"<span size='12000' color='{message_color}'>{message_markup}</span>"
                        )
                        feedback_label.set_line_wrap(True)
                        feedback_label.set_line_wrap_mode(Pango.WrapMode.WORD_CHAR)
                        feedback_label.set_max_width_chars(32)
                        feedback_label.set_justify(Gtk.Justification.LEFT)
                        feedback_label.set_yalign(0.0)
                        feedback_label.set_hexpand(True)
                        container.pack_start(feedback_label, False, False, 0)

                container.show_all()
                row.add(container)
                row.show_all()
                self.detections_list.add(row)

        self.detections_list.show_all()
        self._update_discovery_summary(boxes)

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

    @staticmethod
    def _normalize_label(label: Optional[str]) -> str:
        if label is None:
            return ""
        return str(label).strip().lower()

    def _update_label_last_seen(self, boxes: List[dict]):
        now = time.monotonic()
        for box in boxes:
            normalized = self._normalize_label(box.get("label"))
            if normalized:
                self._label_last_seen[normalized] = now

    def _mark_label_completed(self, normalized_label: str):
        if not normalized_label:
            return
        now = time.monotonic()
        self._completed_pronunciation_labels.add(normalized_label)
        self._label_cooldown_until[normalized_label] = now + PRONUNCIATION_RETRY_COOLDOWN
        self._spoken_labels_session.discard(normalized_label)
        self._set_pronunciation_feedback(normalized_label, "completed")

    def _prune_tracked_labels(self):
        now = time.monotonic()
        # Clean up stale last-seen entries.
        expiry_window = max(PRONUNCIATION_RETRY_COOLDOWN, VISIBILITY_GRACE_PERIOD) * 4.0
        for label, last_seen in list(self._label_last_seen.items()):
            if now - last_seen > expiry_window:
                self._label_last_seen.pop(label, None)

        for label in list(self._spoken_labels_session):
            last_seen = self._label_last_seen.get(label)
            cooldown_until = self._label_cooldown_until.get(label, 0.0)
            if last_seen is None or (now - last_seen) >= PRONUNCIATION_RETRY_COOLDOWN:
                if now >= cooldown_until:
                    self._spoken_labels_session.discard(label)

        for label in list(self._completed_pronunciation_labels):
            cooldown_until = self._label_cooldown_until.get(label, 0.0)
            last_seen = self._label_last_seen.get(label)
            if now >= cooldown_until and (last_seen is None or (now - last_seen) >= PRONUNCIATION_RETRY_COOLDOWN):
                self._completed_pronunciation_labels.discard(label)
                self._label_cooldown_until.pop(label, None)

        for label, feedback in list(self._pronunciation_feedback.items()):
            updated = feedback.get("updated", 0.0)
            if now - updated > expiry_window:
                self._pronunciation_feedback.pop(label, None)

    def _show_listening_status(self, label: str):
        if not self.status_label:
            return False
        escaped_label = GLib.markup_escape_text(label)
        self.status_label.set_markup(
            f"<span size='14000' color='#1e90ff'>🎙️ Listening for '{escaped_label}' now...</span>"
        )
        return False

    def _show_processing_status(self, label: str):
        if not self.status_label:
            return False
        escaped_label = GLib.markup_escape_text(label)
        self.status_label.set_markup(
            f"<span size='14000' color='#1e90ff'>🧠 Thinking about how you said '{escaped_label}'...</span>"
        )
        return False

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
            if self._pronunciation_in_progress:
                logger.debug("No detections this frame; keeping current pronunciation active.")
            else:
                self._cancel_pronunciation_flow(reset_state=True)
            self._prune_tracked_labels()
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

        candidate_boxes: List[dict] = []
        for box in boxes:
            label_text = box.get("label")
            normalized = self._normalize_label(label_text)
            if not normalized:
                continue
            if normalized in self._spoken_labels_session:
                continue
            if normalized in self._completed_pronunciation_labels:
                continue
            candidate_boxes.append(box)

        if not candidate_boxes or self._active_pronunciation_label or self._pronunciation_in_progress:
            if not candidate_boxes:
                logger.debug("No new labels eligible for pronunciation.")
            return

        top_box = max(candidate_boxes, key=lambda box: float(box.get("value", 0.0)))
        label = str(top_box.get("label", "")).strip()
        normalized_label = self._normalize_label(label)
        if not label or not normalized_label:
            return

        score_value = float(top_box.get("value", 0.0))
        score_percent = max(0, int(round(score_value * 100.0)))

        if score_percent == 0:
            return

        self._record_discovery(label, score_value * 100.0)

        logger.info(
            "Detected '%s' with confidence %s%% – initiating pronunciation flow.",
            label,
            score_percent,
        )
        self._spoken_labels_session.add(normalized_label)
        emoji = self._emoji_for_label(label)
        message = f"I can see a {label}!"
        self._last_spoken_message = message
        self.speech_client.speak(message)
        prompt_message = f"Let's say {label} together. When you're ready, say {label} clearly."
        self.speech_client.speak(prompt_message)

        escaped_label = GLib.markup_escape_text(label)
        self.status_label.set_markup(
            f"<span size='14000' color='#1e90ff'>🗣️ When you're ready, say '{escaped_label}'!</span>"
        )

        if self.speech_client.disable_reason and not self._speech_warning_shown:
            self._speech_warning_shown = True
            reason = GLib.markup_escape_text(self.speech_client.disable_reason)
            logger.warning("Speech disabled: %s", self.speech_client.disable_reason)
            self.status_label.set_markup(
                f"<span size='14000' color='#b8860b'>🔇 Camera running. Speech disabled: {reason}</span>"
            )

        self._start_pronunciation_flow(label, normalized_label, attempt=1)

    def _cancel_pronunciation_flow(self, reset_state: bool = False):
        self._reset_pronunciation_state(clear_active=reset_state)

    def _start_pronunciation_flow(self, label: str, normalized_label: str, attempt: int):
        if self._pronunciation_thread and self._pronunciation_thread.is_alive():
            logger.debug("Pronunciation flow already running for '%s'.", self._active_pronunciation_label)
            return

        if not self.audio_recorder.is_available:
            logger.warning("Audio recorder unavailable. Skipping pronunciation exercise for '%s'.", label)
            self._mark_label_completed(normalized_label)
            return

        if not self.speech_recognizer or not self.speech_recognizer.is_available:
            logger.warning("Speech recognizer unavailable. Skipping pronunciation exercise for '%s'.", label)
            self._mark_label_completed(normalized_label)
            return

        logger.info(
            "Starting pronunciation exercise for '%s' (attempt %s, wait=%.1fs, duration=%.1fs)",
            label,
            attempt,
            PRONUNCIATION_PROMPT_WAIT_SECONDS,
            PRONUNCIATION_RECORD_SECONDS,
        )
        self._pronunciation_in_progress = True
        self._active_pronunciation_label = label
        self._pronunciation_cancel_event = threading.Event()
        self._set_pronunciation_feedback(normalized_label, "prompt", label=label)

        thread = threading.Thread(
            target=self._run_pronunciation_exercise,
            name=f"Pronunciation-{normalized_label}-{attempt}",
            args=(label, normalized_label, attempt, self._pronunciation_cancel_event),
            daemon=True,
        )
        self._pronunciation_thread = thread
        thread.start()

    def _run_pronunciation_exercise(
        self,
        label: str,
        normalized_label: str,
        attempt: int,
        cancel_event: threading.Event,
    ):
        logger.debug("Pronunciation thread started for '%s' (attempt %s).", label, attempt)
        wait_seconds = max(0.0, PRONUNCIATION_PROMPT_WAIT_SECONDS)
 
        if wait_seconds > 0:
            logger.debug("Waiting %.1fs before recording '%s'.", wait_seconds, label)
            slept = 0.0
            while slept < wait_seconds:
                if cancel_event.is_set():
                    logger.debug("Pronunciation thread for '%s' cancelled during wait.", label)
                    return
                time.sleep(min(0.1, wait_seconds - slept))
                slept += min(0.1, wait_seconds - slept)
 
        if cancel_event.is_set():
            logger.debug("Pronunciation thread for '%s' cancelled before recording.", label)
            return
 
        if not self._object_currently_visible(normalized_label):
            logger.info("'%s' no longer visible after wait; aborting pronunciation.", label)
            GLib.idle_add(
                self._handle_pronunciation_object_lost,
                label,
                normalized_label,
                attempt,
                priority=GLib.PRIORITY_DEFAULT,
            )
            return
 
        if self.speech_client:
            if not self.speech_client.wait_until_idle(timeout=SPEECH_PROMPT_IDLE_TIMEOUT):
                logger.debug(
                    "Speech prompt still playing for '%s' after %.1fs; proceeding with recording.",
                    label,
                    SPEECH_PROMPT_IDLE_TIMEOUT,
                )
 
        logger.info("Recording pronunciation for '%s' (%.1fs)...", label, PRONUNCIATION_RECORD_SECONDS)
        self._set_pronunciation_feedback(normalized_label, "listening", label=label)
        GLib.idle_add(
            self._show_listening_status,
            label,
            priority=GLib.PRIORITY_DEFAULT,
        )
 
        try:
            if self.speech_recognizer and not self.speech_recognizer.ensure_model_loaded():
                GLib.idle_add(
                    self._handle_pronunciation_error,
                    label,
                    normalized_label,
                    attempt,
                    "Speech recognizer unavailable.",
                    priority=GLib.PRIORITY_DEFAULT,
                )
                logger.info("Speech recognizer unavailable for '%s'.", label)
                return
        except Exception:  # pylint: disable=broad-exception-caught
            logger.exception("Failed to prepare speech recognizer.")
            GLib.idle_add(
                self._handle_pronunciation_error,
                label,
                normalized_label,
                attempt,
                "Failed to initialize speech recognizer.",
                priority=GLib.PRIORITY_DEFAULT,
            )
            return
 
        recording = self.audio_recorder.record(PRONUNCIATION_RECORD_SECONDS)
        if cancel_event.is_set():
            logger.debug("Pronunciation thread for '%s' cancelled after recording.", label)
            return
 
        if recording is None:
            GLib.idle_add(
                self._handle_pronunciation_error,
                label,
                normalized_label,
                attempt,
                "Audio recording failed.",
                priority=GLib.PRIORITY_DEFAULT,
            )
            logger.error("Audio recording failed for '%s'.", label)
            return
 
        logger.info("Captured audio for '%s'. Running Whisper transcription...", label)
        GLib.idle_add(
            self._show_processing_status,
            label,
            priority=GLib.PRIORITY_DEFAULT,
        )
 
        transcription: Optional[str] = None
        if self.speech_recognizer:
            transcription = self.speech_recognizer.transcribe(recording)
 
        if cancel_event.is_set():
            logger.debug("Pronunciation thread for '%s' cancelled after transcription.", label)
            return
 
        logger.info("Scheduling pronunciation result handling for '%s'.", label)
        GLib.idle_add(
            self._handle_pronunciation_result,
            label,
            normalized_label,
            attempt,
            transcription,
            priority=GLib.PRIORITY_DEFAULT,
        )

    def _handle_pronunciation_result(
        self,
        label: str,
        normalized_label: str,
        attempt: int,
        transcription: Optional[str],
    ):
        if self._pronunciation_cancel_event and self._pronunciation_cancel_event.is_set():
            return False

        recognized = (transcription or "").strip()
        escaped_label = GLib.markup_escape_text(label)

        if recognized:
            logger.info("I heard '%s' while practising '%s'.", recognized, label)
        else:
            logger.info("I heard silence while practising '%s'.", label)

        if recognized:
            escaped_transcription = GLib.markup_escape_text(recognized)
            self.status_label.set_markup(
                f"<span size='14000' color='#1e90ff'>🎧 I heard: \"{escaped_transcription}\"</span>"
            )
        else:
            self.status_label.set_markup(
                f"<span size='14000' color='#8b4513'>🤔 I couldn't hear '{escaped_label}' clearly.</span>"
            )

        if self._label_matches_transcription(normalized_label, recognized):
            self._on_pronunciation_success(label, normalized_label, recognized)
        else:
            self._on_pronunciation_failure(label, normalized_label, attempt, recognized)

        return False

    def _handle_pronunciation_error(
        self,
        label: str,
        normalized_label: str,
        attempt: int,
        message: str,
    ):
        logger.error("Pronunciation exercise error for '%s': %s", label, message)
        escaped_message = GLib.markup_escape_text(message)
        self.status_label.set_markup(
            f"<span size='14000' color='#b22222'>⚠️ {escaped_message}</span>"
        )
        self._mark_label_completed(normalized_label)
        self._reset_pronunciation_state(clear_active=True)
        self._set_pronunciation_feedback(normalized_label, "error", message, label=label)
        return False

    def _handle_pronunciation_object_lost(
        self,
        label: str,
        normalized_label: str,
        attempt: int,
    ):
        logger.info("Lost sight of '%s' before pronunciation recording.", label)
        escaped_label = GLib.markup_escape_text(label)
        self.status_label.set_markup(
            f"<span size='14000' color='#cd853f'>👀 I can't see '{escaped_label}' anymore. Please show it to me again.</span>"
        )
        if self.speech_client:
            self.speech_client.speak(f"I can't see the {label} anymore. Please show it to me again when you're ready.")
        self._mark_label_completed(normalized_label)
        self._reset_pronunciation_state(clear_active=True)
        self._set_pronunciation_feedback(normalized_label, "lost", label=label)
        return False

    def _on_pronunciation_success(self, label: str, normalized_label: str, transcription: str):
        logger.info("Pronunciation for '%s' successful: %s", label, transcription)
        if self.speech_client:
            self.speech_client.speak(f"Fantastic! You said {label} perfectly. Great job!")
        escaped_label = GLib.markup_escape_text(label)
        self.status_label.set_markup(
            f"<span size='14000' color='#2e8b57'>🌟 Awesome! You pronounced '{escaped_label}' perfectly.</span>"
        )
        self._mark_label_completed(normalized_label)
        self._reset_pronunciation_state(clear_active=True)
        self._set_pronunciation_feedback(normalized_label, "success", transcription, label=label)

    def _on_pronunciation_failure(
        self,
        label: str,
        normalized_label: str,
        attempt: int,
        recognized: str,
    ):
        logger.info(
            "Pronunciation attempt %s for '%s' did not match. Heard: %s",
            attempt,
            label,
            recognized,
        )

        if not self._object_currently_visible(normalized_label):
            if self.speech_client:
                self.speech_client.speak(f"I can't see the {label} anymore. Please show it to me again and we'll try once more soon.")
            self._mark_label_completed(normalized_label)
            self._reset_pronunciation_state(clear_active=True)
            self._set_pronunciation_feedback(normalized_label, "lost", label=label)
            return

        if MAX_PRONUNCIATION_ATTEMPTS and attempt >= MAX_PRONUNCIATION_ATTEMPTS:
            if self.speech_client:
                self.speech_client.speak(f"Great effort! Let's show the {label} again later and try once more.")
            escaped_label = GLib.markup_escape_text(label)
            self.status_label.set_markup(
                f"<span size='14000' color='#8b4513'>👏 Great try on '{escaped_label}'! Let's show it again later and try once more.</span>"
            )
            self._mark_label_completed(normalized_label)
            self._reset_pronunciation_state(clear_active=True)
            self._set_pronunciation_feedback(normalized_label, "retry", recognized, label=label)
            return

        if self.speech_client:
            if recognized:
                self.speech_client.speak(
                    f"I heard '{recognized}'. Please hold up the {label} again and say {label} clearly."
                )
            else:
                self.speech_client.speak(
                    f"I couldn't hear it that time. Please show me the {label} again and say {label} clearly."
                )
        escaped_label = GLib.markup_escape_text(label)
        self.status_label.set_markup(
            f"<span size='14000' color='#1e90ff'>🔁 Let's show '{escaped_label}' again and give it another try!</span>"
        )
        self._start_pronunciation_flow(label, normalized_label, attempt + 1)
        self._set_pronunciation_feedback(normalized_label, "retry", recognized, label=label)

    def _reset_pronunciation_state(self, clear_active: bool = True):
        if self._pronunciation_cancel_event and not self._pronunciation_cancel_event.is_set():
            self._pronunciation_cancel_event.set()

        logger.debug("Resetting pronunciation state (clear_active=%s).", clear_active)
        if clear_active:
            self._active_pronunciation_label = None
            self._pronunciation_thread = None
            self._pronunciation_cancel_event = None

        self._pronunciation_in_progress = False
        logger.debug("Pronunciation in-progress flag cleared.")

    def _label_matches_transcription(self, normalized_label: str, transcription: str) -> bool:
        if not normalized_label:
            return False
        if not transcription:
            return False
        normalized_transcription = transcription.strip().lower()
        normalized_transcription = "".join(
            ch if ch.isalnum() or ch.isspace() else " " for ch in normalized_transcription
        )
        if not normalized_transcription:
            return False
        words = [word for word in normalized_label.split() if word]
        return all(word in normalized_transcription for word in words)

    def _object_currently_visible(self, normalized_label: str) -> bool:
        if not normalized_label:
            return False
        now = time.monotonic()
        last_seen_time = self._label_last_seen.get(normalized_label)
        if last_seen_time is not None and (now - last_seen_time) <= VISIBILITY_GRACE_PERIOD:
            logger.debug(
                "Label '%s' considered visible (last seen %.2fs ago).",
                normalized_label,
                now - last_seen_time,
            )
            return True
        with self._boxes_lock:
            snapshot = list(self._latest_boxes)
        for box in snapshot:
            label_text = self._normalize_label(box.get("label"))
            if label_text == normalized_label:
                self._label_last_seen[normalized_label] = now
                logger.debug("Label '%s' currently in frame.", normalized_label)
                return True
        logger.debug("Label '%s' not visible right now.", normalized_label)
        return False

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
        self._completed_pronunciation_labels.clear()
        self._reset_pronunciation_state()
        self._discovery_history.clear()
        self._update_discovery_summary([])
        self.video_area.queue_draw()
        return False

    def _on_destroy(self, *_args):
        self.safe_quit()

    def _shutdown(self):
        self._reset_pronunciation_state()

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

        if self._ui_log_handler:
            logging.getLogger().removeHandler(self._ui_log_handler)
            self._ui_log_handler = None

    def _set_pronunciation_feedback(
        self,
        normalized_label: str,
        status: str,
        recognized: Optional[str] = None,
        label: Optional[str] = None,
    ):
        if not normalized_label:
            return
        existing = self._pronunciation_feedback.get(normalized_label, {})
        entry = {
            "status": status,
            "recognized": (recognized.strip() if recognized else None),
            "updated": time.monotonic(),
            "label": label or existing.get("label"),
        }
        self._pronunciation_feedback[normalized_label] = entry
        self._queue_detection_refresh()

    def _queue_detection_refresh(self):
        with self._boxes_lock:
            boxes = [dict(box) for box in self._latest_boxes]
        GLib.idle_add(self._render_detection_list, boxes, priority=GLib.PRIORITY_DEFAULT)

    def _record_discovery(self, label: str, score_percent: Optional[float] = None):
        normalized = self._normalize_label(label)
        if not normalized:
            return

        logger.debug(
            "Recording discovery for '%s' (normalized=%s score=%s)",
            label,
            normalized,
            f"{score_percent:.1f}%" if score_percent is not None else "n/a",
        )

        now = time.monotonic()
        existing_entry: Optional[Dict[str, Any]] = None
        for entry in list(self._discovery_history):
            if entry.get("normalized") == normalized:
                existing_entry = entry
                break

        if existing_entry:
            self._discovery_history.remove(existing_entry)
            entry = existing_entry
        else:
            entry = {"normalized": normalized}

        entry.update(
            {
                "label": label,
                "score": score_percent,
                "last_seen": now,
            }
        )
        self._discovery_history.appendleft(entry)

        # Refresh UI in case the object leaves the frame immediately.
        self._queue_detection_refresh()

    def _update_discovery_summary(self, boxes: List[dict]):
        if not self.discovery_summary_label:
            return

        if boxes:
            top_box = max(boxes, key=lambda box: float(box.get("value", 0.0)))
            label_text = top_box.get("label", "something new")
            score = float(top_box.get("value", 0.0)) * 100.0
            emoji = self._emoji_for_label(label_text)
            escaped_label = GLib.markup_escape_text(str(label_text))
            summary = (
                f"<span size='14000' color='#2e8b57'>Most recent discovery: {emoji} "
                f"{escaped_label} ({score:.0f}% confidence).</span>"
            )
        elif self._discovery_history:
            entry = self._discovery_history[0]
            label_text = entry.get("label", "something new")
            score = entry.get("score")
            emoji = self._emoji_for_label(label_text)
            escaped_label = GLib.markup_escape_text(str(label_text))
            if score is not None:
                summary = (
                    f"<span size='14000' color='#2e8b57'>Most recent discovery: {emoji} "
                    f"{escaped_label} ({float(score):.0f}% confidence).</span>"
                )
            else:
                summary = (
                    f"<span size='14000' color='#2e8b57'>Most recent discovery: {emoji} "
                    f"{escaped_label}. Keep it in view for more details.</span>"
                )
        else:
            summary = (
                "<span size='14000' color='#555555'>Tip: Hold an item steady in front of the camera "
                "and keep the frame bright for the best results.</span>"
            )

        self.discovery_summary_label.set_markup(summary)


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

