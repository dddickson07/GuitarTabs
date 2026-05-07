# video_io.py
# Handles all video reading and writing for the pipeline.
# The rest of the app never touches OpenCV's VideoCapture/VideoWriter directly —
# everything goes through the two classes defined here.

import cv2
from pathlib import Path
from config import (
    DEFAULT_INPUT_PATH, DEFAULT_OUTPUT_PATH,
    OUTPUT_CODEC_PREFERENCE, OUTPUT_MAX_WIDTH,
)


# ── Reader ─────────────────────────────────────────────────────────────────────

class VideoReader:
    """
    Wraps cv2.VideoCapture and exposes a clean iterator interface.

    Usage:
        with VideoReader("input.mp4") as reader:
            for frame in reader:
                process(frame)
    """

    def __init__(self, path: str = DEFAULT_INPUT_PATH):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Video not found: {self.path}")
        self._cap = None

    # ── Context manager ────────────────────────────────────────────────────────

    def __enter__(self):
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open video: {self.path}")
        return self

    def __exit__(self, *_):
        self.release()

    # ── Iteration ──────────────────────────────────────────────────────────────

    def __iter__(self):
        """Yield frames one at a time until the video ends."""
        while True:
            ret, frame = self._cap.read()
            if not ret:
                break
            yield frame

    # ── Metadata helpers ───────────────────────────────────────────────────────

    @property
    def fps(self) -> float:
        """Frames per second of the source video."""
        return self._cap.get(cv2.CAP_PROP_FPS)

    @property
    def frame_count(self) -> int:
        """Total number of frames (may be approximate for some codecs)."""
        return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

    @property
    def width(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    @property
    def height(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    @property
    def duration_seconds(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0

    def release(self):
        if self._cap and self._cap.isOpened():
            self._cap.release()


# ── Writer ─────────────────────────────────────────────────────────────────────

def _open_writer(path: str, fps: float, w: int, h: int):
    """
    Try each codec in OUTPUT_CODEC_PREFERENCE until one opens successfully.
    Returns (cv2.VideoWriter, fourcc_used).
    """
    last_err = None
    for fourcc_name in OUTPUT_CODEC_PREFERENCE:
        try:
            fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
            writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
            if writer.isOpened():
                return writer, fourcc_name
            writer.release()
        except Exception as e:   # pragma: no cover - codec listing varies by build
            last_err = e
    raise RuntimeError(
        f"Could not open VideoWriter for {path} with any of "
        f"{OUTPUT_CODEC_PREFERENCE} (last error: {last_err})"
    )


class VideoWriter:
    """
    Wraps cv2.VideoWriter for writing annotated frames to a new MP4.

    Usage:
        with VideoWriter("output.mp4", fps=30, width=1280, height=720) as writer:
            writer.write(annotated_frame)
    """

    def __init__(
        self,
        path: str = DEFAULT_OUTPUT_PATH,
        fps: float = 30.0,
        width: int = 1280,
        height: int = 720,
    ):
        self.path = Path(path)
        self.fps = fps
        self.width = width
        self.height = height
        self._writer = None
        self.codec_used: str = ""

    # ── Context manager ────────────────────────────────────────────────────────

    def __enter__(self):
        self._writer, self.codec_used = _open_writer(
            str(self.path), self.fps, self.width, self.height,
        )
        return self

    def __exit__(self, *_):
        self.release()

    # ── Writing ────────────────────────────────────────────────────────────────

    def write(self, frame):
        """Write a single annotated frame. Frame must match (width, height)."""
        self._writer.write(frame)

    def release(self):
        if self._writer:
            self._writer.release()


# ── Standalone helper ──────────────────────────────────────────────────────────

def get_video_info(path: str) -> dict:
    """
    Return basic metadata about a video file without keeping it open.
    Useful for logging and sanity checks before the main pipeline runs.
    """
    with VideoReader(path) as reader:
        return {
            "path":     str(reader.path),
            "fps":      reader.fps,
            "frames":   reader.frame_count,
            "width":    reader.width,
            "height":   reader.height,
            "duration": f"{reader.duration_seconds:.1f}s",
        }


# ── Output sizing helper ───────────────────────────────────────────────────────

def output_dimensions(src_w: int, src_h: int) -> tuple:
    """
    Decide the size of the rendered output.  If OUTPUT_MAX_WIDTH is set and
    the source is wider than that, scale down keeping aspect ratio.
    Returns (out_w, out_h, scale) where scale = out_w / src_w.
    """
    if OUTPUT_MAX_WIDTH and src_w > OUTPUT_MAX_WIDTH:
        scale = OUTPUT_MAX_WIDTH / float(src_w)
        out_w = OUTPUT_MAX_WIDTH
        # keep height even — some encoders refuse odd dimensions
        out_h = int(round(src_h * scale)) // 2 * 2
        return out_w, out_h, scale
    return src_w, src_h, 1.0
