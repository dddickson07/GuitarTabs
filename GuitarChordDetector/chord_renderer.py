# chord_renderer.py
# Phase 4: Renders a standard guitar chord diagram box onto a video frame.
#
# Diagram anatomy (drawn top-to-bottom inside the overlay box):
#
#   ┌──────────────────┐
#   │        Am        │  ← chord name
#   │  X  O  ·  ·  O  │  ← per-string indicators: X=mute, O=open, ·=fretted
#   │  ╔══╤══╤══╤══╗  │  ← nut (thick line at top of grid) or fret number
#   │  ║  │  │  ●  ║  │  ← fret 1  (● = finger dot)
#   │  ╠──┼──┼──┼──╣  │
#   │  ║  ●  ●  │  ║  │  ← fret 2
#   │  ╚══╧══╧══╧══╝  │
#   └──────────────────┘
#
# The grid always shows FRET_ROWS fret rows, starting from the lowest
# fretted position in the chord. If a chord is played entirely in open
# position (frets 1-3) the nut is shown as a thick top line.
#
# Performance: each chord diagram is drawn ONCE into a small offscreen tile
# the first time it's requested, then cached.  Subsequent frames just blit
# that tile (with a precomputed alpha mask) onto the live frame in place —
# no per-frame drawing primitives, no per-frame frame.copy().

import cv2
import numpy as np
from typing import Optional

from config import (
    OVERLAY_X, OVERLAY_Y,
    OVERLAY_WIDTH, OVERLAY_HEIGHT,
    COLOUR_BACKGROUND, COLOUR_GRID,
    COLOUR_FINGER, COLOUR_TEXT,
)


# ── Chord shape database ───────────────────────────────────────────────────────
#
# Format: list of 6 integers for strings [low-E, A, D, G, B, high-e]
#   0   → open string
#  -1   → muted / do not play (X)
#   N>0 → fret number where finger is placed

CHORD_SHAPES = {
    # Open chords
    "G":  [ 3,  2,  0,  0,  0,  3],
    "C":  [-1,  3,  2,  0,  1,  0],
    "D":  [-1, -1,  0,  2,  3,  2],
    "Am": [-1,  0,  2,  2,  1,  0],
    "Em": [ 0,  2,  2,  0,  0,  0],
    "E":  [ 0,  2,  2,  1,  0,  0],
    "A":  [-1,  0,  2,  2,  2,  0],
    # Added for the expanded audio-detector vocabulary
    "Dm": [-1, -1,  0,  2,  3,  1],
    "F":  [ 1,  3,  3,  2,  1,  1],   # full barre F
    "Bm": [-1,  2,  4,  4,  3,  2],   # Bm barre at 2nd fret
}

# Number of fret rows always shown in the grid
FRET_ROWS = 4

# Colours
COLOUR_OPEN   = (200, 200, 200)   # hollow circle for open strings
COLOUR_MUTED  = (80,  80,  80)    # X for muted strings
COLOUR_NUT    = (220, 220, 220)   # thick line for open-position nut
COLOUR_BG_ALPHA = 0.82            # overlay transparency (0 = invisible, 1 = opaque)


# ── Layout helper ──────────────────────────────────────────────────────────────

class DiagramLayout:
    """
    Pre-computes all pixel positions for a chord diagram of the given size.
    Separates layout arithmetic from drawing code.
    """

    def __init__(self, x: int, y: int, w: int, h: int):
        pad   = max(8, w // 12)       # outer padding
        top_h = max(28, h // 7)       # height of chord-name band
        ind_h = max(18, h // 11)      # height of open/mute indicator band

        # Grid occupies the remaining vertical space
        grid_top    = y + top_h + ind_h
        grid_bottom = y + h - pad
        grid_left   = x + pad
        grid_right  = x + w - pad

        grid_h = grid_bottom - grid_top
        grid_w = grid_right  - grid_left

        self.x, self.y, self.w, self.h = x, y, w, h
        self.pad      = pad
        self.top_h    = top_h
        self.ind_h    = ind_h

        # Name label centred in the top band
        self.name_centre = (x + w // 2, y + top_h // 2)

        # 6 string x-positions, evenly spaced
        self.string_xs = [
            int(grid_left + i * grid_w / 5)
            for i in range(6)
        ]

        # FRET_ROWS + 1 horizontal line y-positions
        self.fret_ys = [
            int(grid_top + j * grid_h / FRET_ROWS)
            for j in range(FRET_ROWS + 1)
        ]

        # Y centre of each indicator symbol (above the grid)
        self.ind_y = y + top_h + ind_h // 2

        # Dot radius proportional to string spacing
        self.dot_r = max(5, grid_w // 14)


# ── Drawing primitives ─────────────────────────────────────────────────────────

def _draw_background(canvas: np.ndarray, layout: DiagramLayout):
    """Semi-transparent dark rectangle behind the diagram."""
    overlay = canvas.copy()
    cv2.rectangle(
        overlay,
        (layout.x, layout.y),
        (layout.x + layout.w, layout.y + layout.h),
        COLOUR_BACKGROUND, -1
    )
    cv2.addWeighted(overlay, COLOUR_BG_ALPHA, canvas, 1 - COLOUR_BG_ALPHA, 0, canvas)

    # Thin border
    cv2.rectangle(
        canvas,
        (layout.x, layout.y),
        (layout.x + layout.w, layout.y + layout.h),
        COLOUR_GRID, 1
    )


def _draw_name(canvas: np.ndarray, layout: DiagramLayout, chord_name: str):
    """Chord name centred in the top band."""
    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = layout.w / 110.0
    thickness  = max(1, int(font_scale * 2))

    (tw, th), _ = cv2.getTextSize(chord_name, font, font_scale, thickness)
    tx = layout.name_centre[0] - tw // 2
    ty = layout.name_centre[1] + th // 2

    cv2.putText(canvas, chord_name, (tx, ty), font, font_scale, COLOUR_TEXT, thickness, cv2.LINE_AA)


def _draw_indicators(canvas: np.ndarray, layout: DiagramLayout, frets: list):
    """
    Draw per-string open (O) / muted (X) / fretted (·) symbols above the grid.
    frets: list of 6 values [low-E … high-e], 0=open, -1=muted, N=fretted.
    """
    r    = max(4, layout.dot_r // 2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs   = layout.w / 200.0
    th   = max(1, int(fs * 2))

    for i, fret_val in enumerate(frets):
        cx = layout.string_xs[i]
        cy = layout.ind_y

        if fret_val == 0:        # open string — hollow circle
            cv2.circle(canvas, (cx, cy), r, COLOUR_OPEN, 1, cv2.LINE_AA)
        elif fret_val == -1:     # muted — draw X
            cv2.line(canvas, (cx - r, cy - r), (cx + r, cy + r), COLOUR_MUTED, 1, cv2.LINE_AA)
            cv2.line(canvas, (cx + r, cy - r), (cx - r, cy + r), COLOUR_MUTED, 1, cv2.LINE_AA)
        # fretted strings get no symbol above the grid (dot shows inside grid)


def _draw_grid(canvas: np.ndarray, layout: DiagramLayout, base_fret: int, is_open: bool):
    """
    Draw the fret grid: vertical string lines and horizontal fret lines.
    If the chord is in open position (base_fret == 1) draw a thick nut line at top.
    Otherwise print the base fret number to the left.
    """
    # Vertical string lines
    for sx in layout.string_xs:
        cv2.line(canvas,
                 (sx, layout.fret_ys[0]),
                 (sx, layout.fret_ys[-1]),
                 COLOUR_GRID, 1, cv2.LINE_AA)

    # Horizontal fret lines
    for j, fy in enumerate(layout.fret_ys):
        thickness = 3 if (j == 0 and is_open) else 1   # thick nut in open position
        cv2.line(canvas,
                 (layout.string_xs[0],  fy),
                 (layout.string_xs[-1], fy),
                 COLOUR_NUT if (j == 0 and is_open) else COLOUR_GRID,
                 thickness, cv2.LINE_AA)

    # If not open position, label the base fret
    if not is_open and base_fret > 1:
        font = cv2.FONT_HERSHEY_SIMPLEX
        fs   = layout.w / 220.0
        label = f"{base_fret}fr"
        cv2.putText(canvas, label,
                    (layout.string_xs[-1] + 4, layout.fret_ys[0] + 12),
                    font, fs, COLOUR_TEXT, 1, cv2.LINE_AA)


def _draw_finger_dots(canvas: np.ndarray, layout: DiagramLayout,
                      frets: list, base_fret: int):
    """
    Draw a filled circle at each fretted note position inside the grid.
    Converts absolute fret number → row index relative to base_fret.
    """
    for string_idx, fret_val in enumerate(frets):
        if fret_val <= 0:
            continue   # open or muted — no dot inside grid

        row = fret_val - base_fret   # 0-indexed row (0 = first shown fret row)
        if not (0 <= row < FRET_ROWS):
            continue   # outside the visible window

        cx = layout.string_xs[string_idx]
        # Centre dot between fret lines row and row+1
        cy = (layout.fret_ys[row] + layout.fret_ys[row + 1]) // 2

        cv2.circle(canvas, (cx, cy), layout.dot_r, COLOUR_FINGER, -1, cv2.LINE_AA)
        # Thin outline for contrast
        cv2.circle(canvas, (cx, cy), layout.dot_r, COLOUR_GRID, 1, cv2.LINE_AA)


# ── Cached overlay tiles ───────────────────────────────────────────────────────
#
# Each chord diagram is drawn ONCE into a small (h, w, 3) BGR tile plus an
# (h, w, 1) alpha float32 mask in [0, 1].  Pasting onto a live frame is then
# a single vectorised numpy expression — no per-frame drawing primitives.

def _build_overlay_tile(layout: DiagramLayout, chord_name: Optional[str]):
    """
    Draw the diagram for `chord_name` (or the '?' placeholder if None) onto a
    fresh tile sized to the layout, against a "dummy" background that we know
    doesn't blend with itself.  Returns (tile_bgr, alpha_mask).

    Trick: we render twice — once on a black canvas, once on a white canvas.
    Pixels that match the original background unchanged got no draw; pixels
    that differ between the two are the diagram.  This gives us a perfect
    alpha mask without alpha-aware drawing primitives.
    """
    h, w = layout.h, layout.w
    # Local layout with origin (0,0) so we can render onto the tile
    tile_layout = DiagramLayout(0, 0, w, h)

    def _render_onto(bg_value: int) -> np.ndarray:
        canvas = np.full((h, w, 3), bg_value, dtype=np.uint8)
        _draw_background(canvas, tile_layout)
        if chord_name is None:
            font  = cv2.FONT_HERSHEY_SIMPLEX
            scale = w / 80.0
            thick = max(1, int(scale * 2))
            (tw, th), _ = cv2.getTextSize("?", font, scale, thick)
            cv2.putText(canvas, "?",
                        (w // 2 - tw // 2, h // 2 + th // 2),
                        font, scale, COLOUR_MUTED, thick, cv2.LINE_AA)
        else:
            frets        = CHORD_SHAPES[chord_name]
            played_frets = [f for f in frets if f > 0]
            base_fret    = min(played_frets) if played_frets else 1
            is_open      = base_fret == 1

            _draw_name      (canvas, tile_layout, chord_name)
            _draw_indicators(canvas, tile_layout, frets)
            _draw_grid      (canvas, tile_layout, base_fret, is_open)
            _draw_finger_dots(canvas, tile_layout, frets, base_fret)
        return canvas

    on_black = _render_onto(0)
    on_white = _render_onto(255)

    # Per-pixel alpha = how much the rendered output differs from the bg.
    # If on_black == 0 and on_white == 255, the pixel is transparent (alpha 0).
    # If on_black == on_white, the pixel was fully drawn (alpha 1).
    diff  = on_white.astype(np.int16) - on_black.astype(np.int16)  # 0..255
    alpha = 1.0 - (diff.mean(axis=2) / 255.0)
    alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32)
    alpha = alpha[:, :, None]  # (h, w, 1)

    return on_black, alpha


# ── Public renderer ────────────────────────────────────────────────────────────

class ChordRenderer:
    """
    Renders chord diagrams onto video frames.

    Usage:
        renderer = ChordRenderer()
        renderer.render(frame, "Am")   # modifies frame in place; returns it
    """

    # Sentinel key for the "no chord detected" placeholder tile.
    _NO_CHORD_KEY = "__NONE__"

    def __init__(
        self,
        x: int = OVERLAY_X,
        y: int = OVERLAY_Y,
        w: int = OVERLAY_WIDTH,
        h: int = OVERLAY_HEIGHT,
    ):
        self._layout = DiagramLayout(x, y, w, h)
        # Cache: chord_name → (tile_bgr float32, alpha float32 (h,w,1))
        # Tile is stored as float32 already-multiplied-by-alpha so the per-frame
        # blit is a single fma: dst = src * (1-α) + tile_premul.
        self._tile_cache: dict = {}

    # ── Public API ─────────────────────────────────────────────────────────────

    def render(self, frame: np.ndarray, chord_name: Optional[str]) -> np.ndarray:
        """
        Paste the chord diagram for `chord_name` onto `frame` in place.
        If chord_name is None or unknown, falls back to the '?' placeholder.
        Returns the same frame (for fluent chaining).
        """
        key = chord_name if (chord_name in CHORD_SHAPES) else self._NO_CHORD_KEY
        self._blit(frame, key)
        return frame

    def render_no_detection(self, frame: np.ndarray) -> np.ndarray:
        """Backwards-compatible alias for the '?' placeholder tile."""
        self._blit(frame, self._NO_CHORD_KEY)
        return frame

    # ── Internals ──────────────────────────────────────────────────────────────

    def _get_tile(self, key: str):
        cached = self._tile_cache.get(key)
        if cached is not None:
            return cached

        chord = None if key == self._NO_CHORD_KEY else key
        tile_bgr, alpha = _build_overlay_tile(self._layout, chord)

        # Pre-multiply the tile by alpha and pre-compute (1 - alpha) so the
        # per-frame paste is just `dst = src * inv_alpha + premul_tile`.
        tile_f      = tile_bgr.astype(np.float32)
        premul      = tile_f * alpha
        inv_alpha   = (1.0 - alpha).astype(np.float32)

        self._tile_cache[key] = (premul, inv_alpha)
        return self._tile_cache[key]

    def _blit(self, frame: np.ndarray, key: str):
        premul, inv_alpha = self._get_tile(key)
        x, y = self._layout.x, self._layout.y
        h, w = self._layout.h, self._layout.w

        # Clip to frame bounds (defensive — overlay is normally well inside)
        fh, fw = frame.shape[:2]
        x2 = min(x + w, fw)
        y2 = min(y + h, fh)
        if x >= fw or y >= fh or x2 <= x or y2 <= y:
            return

        roi = frame[y:y2, x:x2]
        prem = premul   [:y2 - y, :x2 - x]
        ia   = inv_alpha[:y2 - y, :x2 - x]

        # Vectorised alpha composite, in place.
        np.multiply(roi, ia, out=roi, casting="unsafe")
        np.add     (roi, prem, out=roi, casting="unsafe")


# ── Standalone test ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    """
    Render every chord diagram into a single preview image and display it.
    Press any key to close.
    """
    cols    = len(CHORD_SHAPES)
    W, H    = OVERLAY_WIDTH, OVERLAY_HEIGHT
    padding = 10
    canvas  = np.zeros((H + 2 * padding, cols * (W + padding) + padding, 3), dtype=np.uint8)
    canvas[:] = (50, 50, 50)   # dark grey background

    renderer = ChordRenderer(x=0, y=0, w=W, h=H)

    for col_idx, chord_name in enumerate(CHORD_SHAPES):
        x_off = padding + col_idx * (W + padding)
        tile = canvas[padding: padding + H, x_off: x_off + W]
        # Move the renderer's layout to the tile origin (in absolute canvas coords).
        renderer._layout = DiagramLayout(x_off, padding, W, H)
        renderer._tile_cache.clear()  # tiles depend on layout
        renderer.render(canvas, chord_name)

    cv2.imshow("Chord Diagram Preview — press any key to close", canvas)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
