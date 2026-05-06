# hand_detector.py
# Phase 2: MediaPipe hand landmark detection.
# Updated to use MediaPipe Tasks API (0.10.30+) which replaced mp.solutions.hands.
# Downloads the required model file automatically on first run.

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
                annotated = detector.draw(frame, hand_data)
    """

    def __init__(
        self,
        max_hands:            int   = MAX_HANDS,
        detection_confidence: float = DETECTION_CONFIDENCE,
        tracking_confidence:  float = TRACKING_CONFIDENCE,
    ):
        self._max_hands            = max_hands
        self._detection_confidence = detection_confidence
        self._tracking_confidence  = tracking_confidence
        self._landmarker           = None
        self._prev_landmarks_norm  = None   # for velocity computation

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
        frame_idx and fps are needed by the Tasks VIDEO running mode for
        internal tracking — pass them from the main pipeline loop.
        Returns HandData or None.
        """
        h, w = frame_bgr.shape[:2]

        # Tasks API requires RGB mediapipe.Image
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        # Timestamp must be strictly increasing (in milliseconds)
        timestamp_ms = int(frame_idx * 1000 / fps)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.hand_landmarks:
            self._prev_landmarks_norm = None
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

        # ── Velocity: mean displacement of landmarks vs previous frame ─────────
        velocity = self._compute_velocity(landmarks_norm)
        self._prev_landmarks_norm = landmarks_norm

        return HandData(
            landmarks_norm = landmarks_norm,
            landmarks_px   = landmarks_px,
            frame_shape    = (h, w),
            handedness     = handedness,
            finger_states  = self._compute_finger_states(landmarks_norm),
            velocity       = velocity,
        )

    # ── Drawing ────────────────────────────────────────────────────────────────

    def draw(self, frame_bgr: np.ndarray, hand_data: Optional[HandData]) -> np.ndarray:
        """Draw skeleton and landmark dots onto a copy of the frame."""
        annotated = frame_bgr.copy()
        if hand_data is None:
            return annotated

        for a, b in HAND_CONNECTIONS:
            cv2.line(annotated,
                     hand_data.get_lm_px(a),
                     hand_data.get_lm_px(b),
                     (180, 180, 180), 1)

        fingertip_ids = {LM.THUMB_TIP, LM.INDEX_TIP, LM.MIDDLE_TIP,
                         LM.RING_TIP,  LM.PINKY_TIP}
        for idx, (px, py, _) in enumerate(hand_data.landmarks_px):
            radius = 6 if idx in fingertip_ids else 3
            cv2.circle(annotated, (px, py), radius, COLOUR_LANDMARK, -1)

        return annotated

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
        total = 0.0
        for (x1, y1, _), (x2, y2, _) in zip(self._prev_landmarks_norm, landmarks_norm):
            total += np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        return total / len(landmarks_norm)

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
            annotated = detector.draw(frame, hand_data)

            if hand_data:
                s = "  ".join(
                    f"{k}:{'↑' if v else '↓'}"
                    for k, v in hand_data.finger_states.items()
                )
                cv2.putText(annotated, s, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            cv2.imshow("Hand Detector — press q to quit", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()
