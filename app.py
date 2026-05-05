# =============================================================================
# app.py
# Depth-Gated Temporal Motion Saliency with Segment Anything (SAM)
# -----------------------------------------------------------------------------
# A professional Gradio web interface for interactive demo and evaluation.
#
# Features:
#   • Upload any .mp4 video and process it with one click.
#   • Live slider control over λ (depth gating), α, β, γ (saliency weights).
#   • Real-time per-frame Gradio progress bar during processing.
#   • Output: the full 2×2 "Professor's Dashboard" video.
#   • One-click example videos for instant demo.
#   • Automatic temp-file cleanup after processing.
#
# Usage:
#   python app.py                  # launches on http://localhost:7860
#   python app.py --share          # public Gradio link for remote demos
# =============================================================================

import logging
import os
import sys
import tempfile
import time
import shutil

import cv2
import gradio as gr
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Project root on path
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config
from core.motion_engine  import compute_optical_flow, apply_depth_gating, preprocess_frame
from core.memory_buffer  import TemporalMemoryBuffer
from core.sam_wrapper    import SAMPredictor
from utils.clustering    import get_point_prompts
from utils.visualization import (
    overlay_mask, draw_points,
    create_comparison_grid, save_frame, make_video_writer,
)

try:
    from depth_anything_v2.dpt import DepthAnythingV2
except ImportError as exc:
    raise ImportError(
        "Depth-Anything-V2 is not installed.\n"
        "Run: pip install git+https://github.com/DepthAnything/Depth-Anything-V2"
    ) from exc

# ---------------------------------------------------------------------------
# Import the depth helper from main.py (avoids duplicating the infer logic)
# ---------------------------------------------------------------------------
from main import load_depth_model, infer_depth

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level  = logging.INFO,
    format = "[%(asctime)s]  %(levelname)-8s  %(message)s",
    datefmt= "%H:%M:%S",
)
log = logging.getLogger(__name__)


# =============================================================================
# SECTION 1: LAZY-LOADED MODEL SINGLETONS
# =============================================================================
# Models are expensive to load (~2–5 seconds each). Loading them once at
# startup and reusing across inference calls is critical for a smooth demo.
# A dictionary is used instead of module-level globals so the models can be
# cleanly replaced if the Gradio server is restarted within the same process.

_MODELS: dict = {}


def _get_models() -> tuple:
    """
    Return (depth_model, sam_predictor), loading them on first call.

    This pattern ensures:
      - Models are not loaded if the app is imported but never used.
      - GPU memory is allocated exactly once per server lifetime.
      - Both models share the same config.DEVICE.

    Returns
    -------
    depth_model : DepthAnythingV2
    sam : SAMPredictor
    """
    if "depth" not in _MODELS:
        log.info("First call — loading models into memory ...")
        _MODELS["depth"] = load_depth_model()
        _MODELS["sam"]   = SAMPredictor()
        log.info("Models ready and cached.")
    return _MODELS["depth"], _MODELS["sam"]


# =============================================================================
# SECTION 2: CORE INFERENCE WRAPPER
# =============================================================================

def run_inference(
    input_video: str,
    lambda_val:  float,
    alpha:       float,
    beta:        float,
    gamma:       float,
    progress:    gr.Progress = gr.Progress(track_tqdm=False),
) -> tuple[str | None, str]:
    """
    Process an uploaded video through the full saliency pipeline.

    This function is the bridge between the Gradio UI and the pipeline
    implemented in ``main.py``.  It:
      1. Applies slider values directly to the ``config`` module so every
         downstream function sees the updated hyperparameters.
      2. Iterates the video frame-by-frame, running all six pipeline steps.
      3. Writes the 2×2 dashboard frames to a temp output video.
      4. Returns the output path to Gradio for display.

    Parameters
    ----------
    input_video : str
        File-system path to the uploaded video (provided by Gradio).
    lambda_val : float
        Depth-gating exponential decay rate (Novelty 1).
        Higher → stronger background suppression.
    alpha : float
        Weight for current depth-gated motion M' in saliency formula.
    beta : float
        Weight for Persistence P in saliency formula.
    gamma : float
        Weight for Randomness penalty R in saliency formula.
    progress : gr.Progress
        Gradio progress tracker injected automatically.

    Returns
    -------
    output_video_path : str or None
        Path to the processed dashboard video, or None on failure.
    status_message : str
        Human-readable summary (frame count, timing, device used).
    """
    # ── Input guard ───────────────────────────────────────────────────────────
    if input_video is None or not os.path.isfile(input_video):
        return None, "⚠️  No video uploaded. Please upload an .mp4 file first."

    # ── Apply slider overrides to config (single source of truth) ────────────
    config.LAMBDA_VAL = float(lambda_val)
    config.ALPHA      = float(alpha)
    config.BETA       = float(beta)
    config.GAMMA      = float(gamma)

    log.info(
        "Run started  |  λ=%.2f  α=%.2f  β=%.2f  γ=%.2f  device=%s",
        lambda_val, alpha, beta, gamma, config.DEVICE,
    )

    # ── Load (or reuse cached) models ─────────────────────────────────────────
    try:
        depth_model, sam = _get_models()
    except Exception as exc:
        return None, f"❌  Model loading failed: {exc}"

    # ── Open source video ─────────────────────────────────────────────────────
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        return None, f"❌  Cannot open video: '{input_video}'"

    vid_w        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h        = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # ── Set up temp output file (auto-cleaned after transfer to Gradio) ───────
    tmp_dir    = tempfile.mkdtemp(prefix="dgtms_")
    output_path = os.path.join(tmp_dir, "dashboard_output.mp4")

    # Dashboard resolution: two cells wide, aspect-correct height
    dash_w = config.GRID_CELL_WIDTH * 2
    dash_h = int(dash_w * (vid_h / max(vid_w, 1)))
    video_writer = make_video_writer(output_path, (dash_w, dash_h), fps)

    # ── Stateful pipeline components ──────────────────────────────────────────
    mem_buffer      = TemporalMemoryBuffer(buffer_size=config.BUFFER_SIZE)
    frame_prev_gray = None
    frame_idx       = 0
    t_pipeline_start = time.perf_counter()

    progress(0, desc="Initialising …")

    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            frame_idx += 1

            # ── Gradio progress update ─────────────────────────────────────
            frac = frame_idx / max(total_frames, 1)
            warm = int(mem_buffer.fill_ratio * 100)
            progress(
                frac,
                desc=(
                    f"Frame {frame_idx}/{total_frames}  |  "
                    f"Buffer: {warm}%  |  "
                    f"{'Warming up…' if not mem_buffer.is_warmed_up else '✓ Ready'}"
                ),
            )

            # ── Step 1: Depth estimation ───────────────────────────────────
            depth_map = infer_depth(depth_model, frame_bgr)

            # ── Step 2: Optical flow magnitude ────────────────────────────
            frame_curr_gray = preprocess_frame(frame_bgr)
            magnitude_map   = compute_optical_flow(frame_prev_gray, frame_curr_gray)

            # ── Step 3: Depth gating (Novelty 1) ──────────────────────────
            gated_motion = apply_depth_gating(magnitude_map, depth_map, config.LAMBDA_VAL)

            # ── Step 4: Temporal saliency (Novelty 2) ─────────────────────
            mem_buffer.update(gated_motion)
            saliency_map = mem_buffer.get_final_saliency(
                gated_motion, config.ALPHA, config.BETA, config.GAMMA
            )

            # ── Step 5: Automated prompting ────────────────────────────────
            point_coords, _ = get_point_prompts(
                saliency_map, config.NUM_CLUSTERS,
                config.SALIENCY_THRESHOLD, config.MAX_CLUSTERING_SAMPLES,
            )

            # ── Step 6: SAM segmentation ───────────────────────────────────
            sam.set_image(frame_bgr)
            binary_mask = sam.predict_mask(point_coords)

            # ── Step 7: Dashboard composition ─────────────────────────────
            frame_annotated = draw_points(frame_bgr, point_coords)
            sam_overlay     = overlay_mask(frame_bgr, binary_mask,
                                           config.MASK_COLOR, config.MASK_ALPHA)
            dashboard = create_comparison_grid(
                frame_original = frame_annotated,
                depth_map      = depth_map,
                saliency_map   = saliency_map,
                sam_overlay    = sam_overlay,
                fill_ratio     = mem_buffer.fill_ratio,
            )

            save_frame(dashboard, path="", video_writer=video_writer)

            # ── Frame state update (must be last) ──────────────────────────
            frame_prev_gray = frame_curr_gray

    except Exception as exc:
        log.exception("Pipeline error on frame %d: %s", frame_idx, exc)
        cap.release()
        video_writer.release()
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return None, f"❌  Pipeline error at frame {frame_idx}: {exc}"

    finally:
        cap.release()
        video_writer.release()
        sam.reset_image()

    # ── Timing summary ────────────────────────────────────────────────────────
    elapsed   = time.perf_counter() - t_pipeline_start
    avg_fps   = frame_idx / max(elapsed, 1e-6)
    status_msg = (
        f"✅  Processed {frame_idx} frames in {elapsed:.1f}s  "
        f"({avg_fps:.1f} fps avg)  |  Device: {config.DEVICE.upper()}  |  "
        f"λ={lambda_val:.2f}  α={alpha:.2f}  β={beta:.2f}  γ={gamma:.2f}"
    )
    log.info(status_msg)
    progress(1.0, desc="Complete ✓")

    return output_path, status_msg


# =============================================================================
# SECTION 3: GRADIO INTERFACE DEFINITION
# =============================================================================

# ── CSS: subtle professional styling ─────────────────────────────────────────
_CSS = """
#title-row    { text-align: center; margin-bottom: 4px; }
#abstract-box { background: #1a1a2e; border-radius: 10px;
                padding: 16px 20px; margin-bottom: 12px;
                border-left: 4px solid #4f8ef7; }
#abstract-box p { color: #c9d1d9; font-size: 0.92rem; line-height: 1.6; margin: 0; }
#abstract-box strong { color: #79c0ff; }
.slider-group { background: #0d1117; border-radius: 8px;
                padding: 10px 14px; margin-bottom: 6px; }
#run-btn      { background: linear-gradient(135deg, #4f8ef7, #7c3aed);
                border: none; color: white; font-weight: 600;
                font-size: 1.05rem; border-radius: 8px; }
#status-box   { font-size: 0.85rem; color: #8b949e; }
"""

# ── Novelty abstract text ─────────────────────────────────────────────────────
_ABSTRACT_HTML = """
<div id="abstract-box">
<p>
  This system automatically segments moving foreground objects in video using
  two novel signal-processing stages — <strong>no manual clicks required</strong>.
</p>
<p style="margin-top:8px">
  <strong>Novelty 1 — 3D-Aware Depth Gating:</strong>
  Raw optical flow is multiplied by <em>e<sup>−λD</sup></em>, exponentially
  suppressing motion from background pixels (large depth D) while preserving
  foreground motion (small D). Controlled by the <strong>λ slider</strong>.
</p>
<p style="margin-top:8px">
  <strong>Novelty 2 — Temporal Consistency Memory:</strong>
  A rolling frame buffer computes per-pixel <em>Persistence</em> (reward for
  sustained motion) and <em>Randomness</em> (penalty for flickering noise).
  The composite score <em>S = αM′ + βP − γR</em> filters out leaves/glints
  and highlights true movers. Controlled by the <strong>α, β, γ sliders</strong>.
</p>
</div>
"""

def build_interface() -> gr.Blocks:
    """
    Construct and return the Gradio Blocks interface.

    The layout follows a two-column design:
      Left  — upload, hyperparameter sliders, run button, status.
      Right — output dashboard video, quick-reference formula card.

    Returns
    -------
    gr.Blocks
        The assembled Gradio application (not yet launched).
    """
    with gr.Blocks(
        css   = _CSS,
        title = "Depth-Gated Temporal Motion Saliency",
        theme = gr.themes.Base(
            primary_hue   = "blue",
            neutral_hue   = "slate",
            font          = gr.themes.GoogleFont("Inter"),
        ),
    ) as demo:

        # ── Header ────────────────────────────────────────────────────────────
        with gr.Row(elem_id="title-row"):
            gr.Markdown(
                "# 🎯 Depth-Gated Temporal Motion Saliency\n"
                "### Automatic Zero-Shot Video Segmentation · MobileSAM + Depth-Anything-V2"
            )

        gr.HTML(_ABSTRACT_HTML)

        # ── Main two-column layout ────────────────────────────────────────────
        with gr.Row():

            # ════════════════════════════════════════════
            # LEFT COLUMN — Inputs & Controls
            # ════════════════════════════════════════════
            with gr.Column(scale=1):

                input_video = gr.Video(
                    label   = "📁  Upload Source Video (.mp4)",
                    sources = ["upload"],
                    height  = 240,
                )

                gr.Markdown("---\n#### ⚙️  Hyperparameter Controls")

                with gr.Group(elem_classes="slider-group"):
                    gr.Markdown(
                        "**λ — Depth Gating Strength** *(Novelty 1)*\n"
                        "Higher = more aggressive background suppression."
                    )
                    lambda_slider = gr.Slider(
                        minimum = 0.0, maximum = 5.0,
                        value   = config.LAMBDA_VAL,
                        step    = 0.1,
                        label   = "λ  (Lambda)",
                        info    = "0 = no gating  |  5 = maximum suppression",
                    )

                gr.Markdown("---\n**α, β, γ — Saliency Weights** *(Novelty 2)*  \n`S = α·M′ + β·P − γ·R`")

                with gr.Row():
                    alpha_slider = gr.Slider(
                        minimum = 0.0, maximum = 1.0,
                        value   = config.ALPHA, step = 0.05,
                        label   = "α  (Current Motion)",
                    )
                    beta_slider = gr.Slider(
                        minimum = 0.0, maximum = 1.0,
                        value   = config.BETA,  step = 0.05,
                        label   = "β  (Persistence)",
                    )
                    gamma_slider = gr.Slider(
                        minimum = 0.0, maximum = 1.0,
                        value   = config.GAMMA, step = 0.05,
                        label   = "γ  (Randomness Penalty)",
                    )

                run_btn = gr.Button(
                    "▶  Run Analysis",
                    variant  = "primary",
                    elem_id  = "run-btn",
                )

                status_box = gr.Textbox(
                    label       = "Status",
                    interactive = False,
                    elem_id     = "status-box",
                    lines       = 2,
                    max_lines   = 3,
                )

                # ── Quick-reference card ───────────────────────────────────────
                gr.Markdown(
                    "---\n"
                    "#### 📐  Pipeline Formula Reference\n"
                    "```\n"
                    "M_gated  =  M  ×  exp(−λ · D)\n"
                    "S        =  α·M′  +  β·P  −  γ·R\n"
                    "```\n"
                    "| Symbol | Meaning |\n"
                    "|--------|---------|\n"
                    "| M      | Farneback flow magnitude |\n"
                    "| D      | Normalised monocular depth |\n"
                    "| P      | Pixel-wise temporal mean (persistence) |\n"
                    "| R      | Pixel-wise temporal std-dev (randomness) |\n"
                )

            # ════════════════════════════════════════════
            # RIGHT COLUMN — Output
            # ════════════════════════════════════════════
            with gr.Column(scale=1):

                output_video = gr.Video(
                    label  = "📊  Professor's Dashboard  (2×2 Grid)",
                    height = 480,
                )

                gr.Markdown(
                    "**Dashboard Quadrants:**\n"
                    "| Panel | Content |\n"
                    "|-------|---------|\n"
                    "| Top-Left    | Input frame + prompt points |\n"
                    "| Top-Right   | Depth map (COLORMAP_MAGMA) |\n"
                    "| Bottom-Left | Temporal saliency S (COLORMAP_JET) |\n"
                    "| Bottom-Right| Final SAM segmentation overlay |\n\n"
                    "_Buffer warm-up progress bar is shown at the bottom of the grid._"
                )

        # ── Example videos ────────────────────────────────────────────────────
        example_dir = os.path.join(ROOT, "examples")
        example_files = []
        if os.path.isdir(example_dir):
            example_files = [
                [os.path.join(example_dir, f),
                 config.LAMBDA_VAL, config.ALPHA, config.BETA, config.GAMMA]
                for f in sorted(os.listdir(example_dir))
                if f.lower().endswith((".mp4", ".avi", ".mov"))
            ]

        if example_files:
            gr.Examples(
                examples = example_files,
                inputs   = [input_video, lambda_slider,
                            alpha_slider, beta_slider, gamma_slider],
                label    = "🎬  Example Videos (click to load)",
                cache_examples = False,
            )
        else:
            gr.Markdown(
                "> 💡 **Tip:** Place example `.mp4` files in an `examples/` folder "
                "next to `app.py` to enable one-click demo loading."
            )

        # ── Ablation guide accordion ──────────────────────────────────────────
        with gr.Accordion("🔬  Live Ablation Guide — Impress the Professor", open=False):
            gr.Markdown(
                "Use these slider settings to demonstrate each novelty in isolation:\n\n"
                "**Show Novelty 1 (Depth Gating) in action:**\n"
                "- Set λ = 0.0 → background motion is NOT suppressed. Notice noisy saliency map.\n"
                "- Set λ = 3.0 → background sharply suppressed. Saliency focuses on foreground.\n\n"
                "**Show Novelty 2 (Temporal Memory) in action:**\n"
                "- Set β = 0.0, γ = 0.0 → pure instantaneous motion. Leaves / noise flicker in.\n"
                "- Set β = 0.8, γ = 0.4 → persistent movers rewarded, noise penalised.\n\n"
                "**Optimal balanced settings (recommended for demo):**\n"
                "```\n"
                "λ = 2.0   α = 0.4   β = 0.5   γ = 0.3\n"
                "```\n"
                "**Cold-start observation:** Watch the bottom progress bar fill during "
                "the first 10 frames. The saliency map visibly sharpens as temporal "
                "history accumulates."
            )

        # ── Wire up the Run button ────────────────────────────────────────────
        run_btn.click(
            fn      = run_inference,
            inputs  = [input_video, lambda_slider,
                       alpha_slider, beta_slider, gamma_slider],
            outputs = [output_video, status_box],
        )

    return demo


# =============================================================================
# SECTION 4: LAUNCH
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Gradio UI — Depth-Gated Temporal Motion Saliency"
    )
    parser.add_argument(
        "--share", action="store_true",
        help="Create a public Gradio share link (useful for remote demos).",
    )
    parser.add_argument(
        "--port", type=int, default=7860,
        help="Local port to serve the Gradio app on. Default: 7860.",
    )
    parser.add_argument(
        "--no-preload", action="store_true",
        help="Skip model preloading at startup (models load on first inference).",
    )
    args = parser.parse_args()

    # ── Optional model preload for instant first-inference ───────────────────
    if not args.no_preload:
        log.info("Pre-loading models at startup (use --no-preload to skip) ...")
        try:
            _get_models()
        except Exception as exc:
            log.warning("Model preload failed (will retry on first run): %s", exc)

    # ── Build and launch ──────────────────────────────────────────────────────
    log.info("Launching Gradio interface on port %d ...", args.port)
    demo = build_interface()
    demo.launch(
        server_port    = args.port,
        share          = args.share,
        show_error     = True,
        favicon_path   = None,
    )
