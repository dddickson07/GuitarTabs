# config.py
# Central configuration for the Guitar Chord Detector pipeline.
# Edit these values to tune behavior without touching core logic.

# ── Video I/O ─────────────────────────────────────────────────────────────────
DEFAULT_INPUT_PATH  = "input.mp4"
DEFAULT_OUTPUT_PATH = "output_annotated.mp4"

# ── MediaPipe Hand Detection ───────────────────────────────────────────────────
# Detect up to 2 hands so we can pick the correct one
MAX_HANDS = 2

# Confidence thresholds for detection and tracking (0.0 – 1.0)
DETECTION_CONFIDENCE  = 0.7
TRACKING_CONFIDENCE   = 0.5

# Which hand makes the chord shapes?
#   "Left"  → right-handed player (left hand frets, right hand strums)
#   "Right" → left-handed player  (right hand frets, left hand strums)
# MediaPipe labels hands from the player's own perspective (not the camera mirror).
FRETTING_HAND = "Left"

# ── Chord Detection ────────────────────────────────────────────────────────────
# Frames the hand must stay stable before a chord is confirmed.
# At 30 fps, 20 frames ≈ 0.67 s — long enough to ignore strumming transients.
CHORD_STABILITY_FRAMES = 20

# Motion gate: maximum mean landmark displacement (normalised 0-1) allowed
# between consecutive frames before chord classification is skipped.
# Strumming typically moves >0.04 per frame; held chords move <0.015.
MOTION_THRESHOLD = 0.02

# Target chords for this version of the app
TARGET_CHORDS = ["G", "C", "D", "Am", "Em", "E", "A"]

# ── Overlay / Rendering ────────────────────────────────────────────────────────
# Position of the chord diagram on the output frame (top-left corner, in pixels)
OVERLAY_X = 20
OVERLAY_Y = 20

# Size of the rendered chord diagram box (width x height, in pixels)
OVERLAY_WIDTH  = 160
OVERLAY_HEIGHT = 200

# Colour palette (BGR format for OpenCV)
COLOUR_BACKGROUND  = (30,  30,  30)   # dark grey box
COLOUR_GRID        = (200, 200, 200)  # fret/string lines
COLOUR_FINGER      = (0,   200, 255)  # finger dot fill
COLOUR_TEXT        = (255, 255, 255)  # chord name text
COLOUR_LANDMARK    = (0,   255,   0)  # hand landmark dots on video

# ── Tab Generation ─────────────────────────────────────────────────────────────
DEFAULT_TAB_PATH = "output_tabs.txt"

# Minimum duration (in seconds) a chord must be held to appear in the tab
MIN_CHORD_DURATION = 0.3
