# app.py
# ============================================================================
# Gradio web UI for the Guitar Chord Detector.
#
# Drag-and-drop a video file (or paste a YouTube URL), pick a couple of
# options, and get back:
#   • an annotated video (chord diagram + hand skeleton overlay)
#   • a downloadable .txt tab file
#   • a chord timeline table
#
# Run locally:
#   source venv/bin/activate
#   python app.py
# Then open the printed http://127.0.0.1:7860 URL in your browser.
# ============================================================================

from __future__ import annotations

import tempfile
import uuid
import warnings
from pathlib import Path
from typing import Optional, Tuple

import gradio as gr

warnings.filterwarnings("ignore", category=UserWarning)

from pipeline     import render_video
from video_source import resolve_input


# ── Output workspace ────────────────────────────────────────────────────────

OUT_ROOT = Path(tempfile.gettempdir()) / "guitar_chord_app_outputs"
OUT_ROOT.mkdir(parents=True, exist_ok=True)


def _new_job_dir() -> Path:
    d = OUT_ROOT / uuid.uuid4().hex[:8]
    d.mkdir(parents=True, exist_ok=True)
    return d


# ── Core processing (with Gradio progress) ──────────────────────────────────

def process(
    video_file:  Optional[str],
    youtube_url: str,
    skip_video:  bool,
    show_hands:  bool,
    progress: gr.Progress = gr.Progress(track_tqdm=False),
) -> Tuple[Optional[str], Optional[str], str, str]:
    """
    Returns: (annotated_video_path or None,
              tab_file_path or None,
              chord_timeline_markdown,
              status_text)
    """
    # Resolve input
    if video_file:
        src = video_file
    elif youtube_url and youtube_url.strip():
        src = youtube_url.strip()
    else:
        return None, None, "", "Please upload a video or paste a YouTube URL."

    job_dir   = _new_job_dir()
    out_video = str(job_dir / "annotated.mp4")
    out_tabs  = str(job_dir / "tabs.txt")

    try:
        progress(0.0, desc="Resolving input…")
        input_path = resolve_input(src)

        result = render_video(
            input_path   = input_path,
            output_path  = None if skip_video else out_video,
            tab_path     = out_tabs,
            skip_video   = skip_video,
            show_hands   = show_hands,
            progress     = lambda f, d: progress(f, desc=d),
            log          = lambda *_a, **_k: None,    # quiet in the UI
        )

        timeline_md = _segments_to_markdown(result.segments)
        n_real      = sum(1 for s in result.segments if s.chord != "N")
        if skip_video:
            status = (
                f"Detected {n_real} chord segments. "
                f"Wrote {result.n_tab_segments} tab segment(s). "
                f"(Video rendering skipped.)"
            )
            return None, out_tabs, timeline_md, status

        status = (
            f"Detected {n_real} chord segments. "
            f"Wrote {result.n_tab_segments} tab segment(s) and annotated video."
        )
        return out_video, out_tabs, timeline_md, status

    except Exception as e:
        return None, None, "", f"Error: {type(e).__name__}: {e}"


# ── Helpers ─────────────────────────────────────────────────────────────────

def _segments_to_markdown(segments) -> str:
    rows = [s for s in segments if s.chord != "N"]
    if not rows:
        return "_No chords detected._"
    lines = [
        "| # | Start | End | Duration | Chord |",
        "|---|-------|-----|----------|-------|",
    ]
    for i, s in enumerate(rows, 1):
        lines.append(
            f"| {i} | {s.start:6.2f}s | {s.end:6.2f}s | {s.duration():4.1f}s | **{s.chord}** |"
        )
    return "\n".join(lines)


# ── Gradio UI ───────────────────────────────────────────────────────────────

def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Guitar Chord Detector", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # Guitar Chord Detector
            Drop in a video of someone playing guitar — get back the same video
            annotated with chord diagrams, plus a `.txt` tab file.

            **Vocabulary:** G, C, D, Am, Em, E, A, Dm, F, Bm
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                video_in = gr.Video(label="Upload a video", sources=["upload"])
                yt_url   = gr.Textbox(
                    label="…or paste a YouTube URL",
                    placeholder="https://youtu.be/...",
                )
                with gr.Row():
                    skip_video = gr.Checkbox(label="Skip video render (tabs only — much faster)", value=False)
                    show_hands = gr.Checkbox(label="Show hand skeleton overlay", value=True)
                run_btn = gr.Button("Detect chords", variant="primary")
                status   = gr.Textbox(label="Status", interactive=False)

            with gr.Column(scale=1):
                video_out = gr.Video(label="Annotated video", interactive=False)
                tabs_out  = gr.File(label="Tab file (.txt)", interactive=False)
                timeline_out = gr.Markdown(label="Chord timeline")

        run_btn.click(
            process,
            inputs=[video_in, yt_url, skip_video, show_hands],
            outputs=[video_out, tabs_out, timeline_out, status],
        )

        gr.Markdown(
            """
            ---
            **Tips:**
            - First run on a clip downloads MediaPipe assets and warms caches; later runs are faster.
            - Audio quality matters more than video quality — chord detection is audio-driven.
            - Use **Skip video render** for a quick chords-only pass on long clips.
            - Turning off **Show hand skeleton overlay** roughly halves the render time.
            """
        )

    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.queue(max_size=4).launch(
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True,
        inbrowser=True,
    )
