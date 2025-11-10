import logging
import os
import signal
import threading
from typing import Dict, List, Optional, Tuple

import cv2
import gi
import numpy as np

os.environ.setdefault("XDG_RUNTIME_DIR", "/run/user/1000/")
os.environ.setdefault("WAYLAND_DISPLAY", "wayland-1")
os.environ.setdefault("DISPLAY", ":0")

gi.require_version("Gtk", "3.0")
gi.require_version("GdkPixbuf", "2.0")
from edge_impulse_linux.image import ImageImpulseRunner
from gi.repository import Gdk, GdkPixbuf, GLib, Gtk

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

        self._build_ui()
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

        frame_header = Gtk.Label(xalign=0.0)
        frame_header.set_use_markup(True)
        frame_header.set_markup("<span size='20000' weight='bold'>Current Frame</span>")
        info_panel.pack_start(frame_header, False, False, 0)

        self.status_label = Gtk.Label(xalign=0.0)
        self.status_label.set_use_markup(True)
        self.status_label.set_line_wrap(True)
        self.status_label.set_markup("<span size='14000'>Initializing model...</span>")
        info_panel.pack_start(self.status_label, False, False, 0)

        self.inference_time_label = Gtk.Label(xalign=0.0)
        self.inference_time_label.set_use_markup(True)
        info_panel.pack_start(self.inference_time_label, False, False, 0)

        info_panel.pack_start(Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL), False, True, 0)

        detections_header = Gtk.Label(xalign=0.0)
        detections_header.set_use_markup(True)
        detections_header.set_markup("<span size='18000' weight='bold'>Detections</span>")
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
            self.status_label.set_markup(f"<span size='14000' color='#b22222'>{escaped}</span>")
            raise FileNotFoundError(message)

        self.runner = ImageImpulseRunner(MODEL_FILE)

        try:
            self.runner.init()
        except Exception as exc:  # pylint: disable=broad-exception-caught
            message = f"Failed to initialize model: {exc}"
            logger.exception(message)
            escaped = GLib.markup_escape_text(message)
            self.status_label.set_markup(f"<span size='14000' color='#b22222'>{escaped}</span>")
            raise

        self.status_label.set_markup(
            "<span size='14000' color='#2e8b57'>Model initialized. Starting camera...</span>"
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

        if inference_time_ms:
            self.inference_time_label.set_markup(
                f"<span size='14000'>Inference time: {inference_time_ms:.1f} ms</span>"
            )
        else:
            self.inference_time_label.set_markup("")

        self.status_label.set_markup("<span size='14000' color='#2e8b57'>Camera running.</span>")
        return False

    def _render_detection_list(self, boxes: List[dict]):
        for child in list(self.detections_container.get_children()):
            self.detections_container.remove(child)

        if not boxes:
            empty_label = Gtk.Label(xalign=0.0)
            empty_label.set_use_markup(True)
            empty_label.set_markup("<span size='16000' weight='bold' color='#808080'>No detections</span>")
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
                markup = (
                    f"<span size='20000' weight='bold' color='{color_hex}'>{idx}. {label_text}</span>\n"
                    f"<span size='14000' color='{color_hex}'>{score:.1f}% • {width}x{height} @ ({x_pos}, {y_pos})</span>"
                )
                detection_label = Gtk.Label(xalign=0.0)
                detection_label.set_use_markup(True)
                detection_label.set_markup(markup)
                detection_label.set_justify(Gtk.Justification.LEFT)
                detection_label.set_line_wrap(True)
                self.detections_container.pack_start(detection_label, False, False, 0)

        self.detections_container.show_all()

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
        self.status_label.set_markup(f"<span size='14000' color='#b22222'>{escaped}</span>")
        self.inference_time_label.set_markup("")
        self._render_detection_list([])
        self._latest_frame_pixbuf = None
        self._scaled_frame_cache = (0, 0, None)
        self.video_area.queue_draw()
        return False

    def _on_destroy(self, *_args):
        self.safe_quit()

    def _shutdown(self):
        if self.worker:
            self.worker.stop()
            self.worker.join(timeout=2.0)
            self.worker = None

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

