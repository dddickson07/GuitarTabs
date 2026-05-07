# hand_detector.py
# Phase 2: MediaPipe hand landmark detection.
# Updated to use MediaPipe Tasks API (0.10.30+) which replaced mp.solutions.hands.
# Downloads the required model file automatically on first run.
#
# Performance notes (these dominate the render loop on most clips):
#   • MediaPipe is the single biggest cost in the video pipeline — typically
#     ~80-90% of total render time on a CPU-only machine.
#   • We feed it a *downscaled* RGB frame (HAND_DETECTION_MAX_SIDE) since the
#     model accepts 256-ish input internally anyway.  Landmarks come back
#     normalised so they re-project onto the original frame for free.
#   • We run detection only every HAND_DETECTION_INTERVAL frames and reuse
#     the last result for in-between frames.  At interval=2 the visible
#     skeleton is indistinguishable from interval=1 on 24-30 fps footage.

import cv2
import mediapipe as mp
import numpy as np
import urllib.request
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from config import (
    MAX_HANDS,
    DETECTION_CONFIDENCE,
    TRACKING_CONFIDENCE,
    COLOUR_LANDMARK,
    FRETTING_HAND,
    HAND_DETECTION_MAX_SIDE,
    HAND_DETECTION_INTERVAL,
)

# ── Model file ─────────────────────────────────────────────────────────────────
# The Tasks API requires a .task model bundle. We download it once and cache it.
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).parent / "hand_landmarker.task"

def _ensure_model():
    """Download the hand landmarker model if not already present."""
    if MODEL_PATH.exists():
        return
    print(f"  Downloading MediaPipe hand model → {MODEL_PATH.name} ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("  Download complete.")


# ── Hand skeleton connections (fixed 21-point topology) ───────────────────────
# Defined here so we don't depend on mp.solutions for drawing.
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),          # thumb
    (0,5),(5,6),(6,7),(7,8),          # index
    (5,9),(9,10),(10,11),(11,12),     # middle
    (9,13),(13,14),(14,15),(15,16),   # ring
    (13,17),(17,18),(18,19),(19,20),  # pinky
    (0,17),                           # palm base
]


# ── Landmark indices (MediaPipe 21-point hand model) ──────────────────────────

class LM:
    """MediaPipe hand landmark indices."""
    WRIST      = 0
    THUMB_CMC  = 1;  THUMB_MCP  = 2;  THUMB_IP   = 3;  THUMB_TIP  = 4
    INDEX_MCP  = 5;  INDEX_PIP  = 6;  INDEX_DIP  = 7;  INDEX_TIP  = 8
    MIDDLE_MCP = 9;  MIDDLE_PIP = 10; MIDDLE_DIP = 11; MIDDLE_TIP = 12
    RING_MCP   = 13; RING_PIP   = 14; RING_DIP   = 15; RING_TIP   = 16
    PINKY_MCP  = 17; PINKY_PIP  = 18; PINKY_DIP  = 19; PINKY_TIP  = 20


_FINGERTIP_IDS = frozenset({LM.THUMB_TIP, LM.INDEX_TIP, LM.MIDDLE_TIP,
                            LM.RING_TIP,  LM.PINKY_TIP})


# ── Data structure returned to the rest of the pipeline ───────────────────────

@dataclass
class HandData:
    """
    Normalised landmark data for one detected hand.

    landmarks_norm : list of 21 (x, y, z) tuples in [0,1] relative to frame.
    landmarks_px   : same points as absolute pixel (x, y, z) coords.
    frame_shape    : (height, width) of source frame.
    handedness     : "Left" or "Right" as reported by MediaPipe.
    finger_states  : dict finger_name → True (raised) / False (curled).
    """
    landmarks_norm : list  = field(default_factory=list)
    landmarks_px   : list  = field(default_factory=list)
    frame_shape    : tuple = (0, 0)
    handedness     : str   = "Unknown"
    finger_states  : dict  = field(default_factory=dict)
    velocity       : float = 0.0   # mean landmark displacement vs previous frame

    def get_lm_px(self, index: int) -> tuple:
        return self.landmarks_px[index][:2]

    def get_lm_norm(self, index: int) -> tuple:
        return self.landmarks_norm[index]


# ── Detector ───────────────────────────────────────────────────────────────────

class HandDetector:
    """
    Detects hand landmarks using the MediaPipe Tasks API (0.10.30+).

    Usage:
        detector = HandDetector()
        with detector:
            for frame_idx, frame in enumerate(video):
                hand_data = detector.detect(frame, frame_idx, fps)
                detector.draw_inplace(frame, hand_data)   # mutates `frame`
    """

    def __init__(
        self,
        max_hands:            int   = MAX_HANDS,
        detection_confidence: float = DETECTION_CONFIDENCE,
        tracking_confidence:  float = TRACKING_CONFIDENCE,
        max_input_side:       int   = HAND_DETECTION_MAX_SIDE,
        detect_interval:      int   = HAND_DETECTION_INTERVAL,
    ):
        self._max_hands            = max_hands
        self._detection_confidence = detection_confidence
        self._tracking_confidence  = tracking_confidence
        self._max_input_side       = max_input_side
        self._detect_interval      = max(1, detect_interval)
        self._landmarker           = None
        self._prev_landmarks_norm  = None   # for velocity computation
        self._last_result          = None   # cached HandData for skipped frames

    # ── Context manager ────────────────────────────────────────────────────────

    def __enter__(self):
        _ensure_model()

        base_opts = mp_python.BaseOptions(model_asset_path=str(MODEL_PATH))
        options   = mp_vision.HandLandmarkerOptions(
            base_options                  = base_opts,
            running_mode                  = mp_vision.RunningMode.VIDEO,
            num_hands                     = self._max_hands,
            min_hand_detection_confidence = self._detection_confidence,
            min_hand_presence_confidence  = self._detection_confidence,
            min_tracking_confidence       = self._tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self._landmarker:
            self._landmarker.close()

    # ── Detection ──────────────────────────────────────────────────────────────

    def detect(
        self,
        frame_bgr:  np.ndarray,
        frame_idx:  int   = 0,
        fps:        float = 30.0,
    ) -> Optional[HandData]:
        """
        Run MediaPipe on one BGR frame.

        For frames where (frame_idx % detect_interval) != 0 we return the
        most recent result without re-running the model — at typical video
        frame rates the hand barely moves between frames.

        frame_idx and fps are needed by the Tasks VIDEO running mode for
        internal tracking — pass them from the main pipeline loop.
        """
        # Frame-skipping: reuse last result on intermediate frames.
        if frame_idx > 0 and (frame_idx % self._detect_interval) != 0:
            return self._last_result

        h, w = frame_bgr.shape[:2]

        # Downscale before colour-converting → BGR2RGB on a smaller buffer
        # is significantly cheaper than on a 1080p frame.
        max_side = max(h, w)
        if self._max_input_side and max_side > self._max_input_side:
            scale = self._max_input_side / float(max_side)
            small_w = int(round(w * scale))
            small_h = int(round(h * scale))
            small = cv2.resize(frame_bgr, (small_w, small_h),
                               interpolation=cv2.INTER_AREA)
        else:
            small = frame_bgr

        frame_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        # Timestamp must be strictly increasing (in milliseconds)
        timestamp_ms = int(frame_idx * 1000 / fps)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.hand_landmarks:
            self._prev_landmarks_norm = None
            self._last_result = None
            return None

        # ── Pick the fretting hand ─────────────────────────────────────────────
        # Prefer the hand whose reported handedness matches FRETTING_HAND.
        # If MediaPipe only sees one hand (common when the other is out of frame),
        # use it regardless — it's probably the fretting hand.
        chosen_idx = 0
        if result.handedness:
            for i, h_list in enumerate(result.handedness):
                label = h_list[0].display_name  # "Left" or "Right"
                if label == FRETTING_HAND:
                    chosen_idx = i
                    break

        hand_lms   = result.hand_landmarks[chosen_idx]
        handedness = (
            result.handedness[chosen_idx][0].display_name
            if result.handedness else "Unknown"
        )

        landmarks_norm = [(lm.x, lm.y, lm.z) for lm in hand_lms]
        landmarks_px   = [
            (int(lm.x * w), int(lm.y * h), lm.z)
            for lm in hand_lms
        ]

        velocity = self._compute_velocity(landmarks_norm)
        self._prev_landmarks_norm = landmarks_norm

        data = HandData(
            landmarks_norm = landmarks_norm,
            landmarks_px   = landmarks_px,
            frame_shape    = (h, w),
            handedness     = handedness,
            finger_states  = self._compute_finger_states(landmarks_norm),
            velocity       = velocity,
        )
        self._last_result = data
        return data

    # ── Drawing ────────────────────────────────────────────────────────────────

    def draw_inplace(self, frame_bgr: np.ndarray,
                     hand_data: Optional[HandData]) -> np.ndarray:
        """
        Draw the skeleton onto `frame_bgr` IN PLACE.  Returns the same array.

        This used to do `frame_bgr.copy()` for every frame, which is one of
        the largest per-frame allocations in the loop — eliminated.
        """
        if hand_data is None:
            return frame_bgr

        for a, b in HAND_CONNECTIONS:
            cv2.line(frame_bgr,
                     hand_data.get_lm_px(a),
                     hand_data.get_lm_px(b),
                     (180, 180, 180), 1)

        for idx, (px, py, _) in enumerate(hand_data.landmarks_px):
            radius = 6 if idx in _FINGERTIP_IDS else 3
            cv2.circle(frame_bgr, (px, py), radius, COLOUR_LANDMARK, -1)

        return frame_bgr

    # Backwards-compatible alias — old call sites used `draw(frame, data)` and
    # expected a copy.  We still return the (mutated) frame, but no longer
    # allocate.  Any caller that needs an untouched original should clone
    # before calling.
    def draw(self, frame_bgr: np.ndarray,
             hand_data: Optional[HandData]) -> np.ndarray:
        return self.draw_inplace(frame_bgr, hand_data)

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _compute_velocity(self, landmarks_norm: list) -> float:
        """
        Mean Euclidean displacement (normalised) of all 21 landmarks
        compared to the previous frame.  Returns 0.0 on the first frame.
        High velocity → hand is moving (strumming / transitioning).
        Low velocity  → hand is still  (holding a chord shape).
        """
        if self._prev_landmarks_norm is None:
            return 0.0
        # Vectorised — was a Python `for` + sqrt loop.
        prev = np.asarray(self._prev_landmarks_norm, dtype=np.float32)[:, :2]
        cur  = np.asarray(landmarks_norm,             dtype=np.float32)[:, :2]
        return float(np.linalg.norm(cur - prev, axis=1).mean())

    def _compute_finger_states(self, lms: list) -> dict:
        """
        True = finger raised (not pressing string), False = finger curled (pressing).
        Compares fingertip y-coord to MCP knuckle y-coord (smaller y = higher on screen).
        """
        finger_pairs = {
            "thumb":  (LM.THUMB_TIP,  LM.THUMB_MCP),
            "index":  (LM.INDEX_TIP,  LM.INDEX_MCP),
            "middle": (LM.MIDDLE_TIP, LM.MIDDLE_MCP),
            "ring":   (LM.RING_TIP,   LM.RING_MCP),
            "pinky":  (LM.PINKY_TIP,  LM.PINKY_MCP),
        }
        return {
            name: lms[tip][1] < lms[mcp][1]
            for name, (tip, mcp) in finger_pairs.items()
        }


# ── Standalone webcam test ─────────────────────────────────────────────────────

if __name__ == "__main__":
    """Live webcam test — press 'q' to quit."""
    cap      = cv2.VideoCapture(0)
    fps      = cap.get(cv2.CAP_PROP_FPS) or 30.0
    detector = HandDetector()

    with detector:
        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            hand_data = detector.detect(frame, frame_idx, fps)
            detector.draw_inplace(frame, hand_data)

            if hand_data:
                s = "  ".join(
                    f"{k}:{'↑' if v else '↓'}"
                    for k, v in hand_data.finger_states.items()
                )
                cv2.putText(frame, s, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            cv2.imshow("Hand Detector — press q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()
