# =============================================================================
# main.py
# Depth-Gated Temporal Motion Saliency with Segment Anything (SAM)
# -----------------------------------------------------------------------------
# Entry point for offline video processing.
# Orchestrates the full pipeline frame-by-frame:
#
#   Frame_t
#     │
#     ├─[1]─▶ Depth-Anything-V2  ──────────────▶ D (normalised depth)
#     │
#     ├─[2]─▶ Farneback Flow     ──────────────▶ M (flow magnitude)
#     │
#     ├─[3]─▶ Depth Gating       (M × e^-λD) ──▶ M_gated
#     │
#     ├─[4]─▶ Temporal Buffer    (α·M'+β·P−γ·R)▶ S (final saliency)
#     │
#     ├─[5]─▶ K-Means Clustering ──────────────▶ point_coords (K,2)
#     │
#     ├─[6]─▶ MobileSAM          ──────────────▶ binary_mask
#     │
#     └─[7]─▶ Visualization      ──────────────▶ 2×2 dashboard
#
# Usage:
#   python main.py --input path/to/video.mp4
#   python main.py --input path/to/video.mp4 --output results/out.mp4 --show
#
# =============================================================================

import argparse
import logging
import os
import sys
import time

import cv2
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Project root on sys.path so all internal imports resolve correctly when
# main.py is called from any working directory.
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config
from core.motion_engine   import compute_optical_flow, apply_depth_gating, preprocess_frame
from core.memory_buffer   import TemporalMemoryBuffer
from core.sam_wrapper     import SAMPredictor
from utils.clustering     import get_point_prompts
from utils.visualization  import (
    overlay_mask,
    get_heatmap,
    draw_points,
    create_comparison_grid,
    save_frame,
    make_video_writer,
)

# ---------------------------------------------------------------------------
# Depth-Anything-V2 import.
# The official repo exposes the model class at:
#   depth_anything_v2/dpt.py  →  DepthAnythingV2
# Install via: pip install git+https://github.com/DepthAnything/Depth-Anything-V2
# ---------------------------------------------------------------------------
try:
    from depth_anything_v2.dpt import DepthAnythingV2
except ImportError as exc:
    raise ImportError(
        "Depth-Anything-V2 is not installed.\n"
        "Run: pip install git+https://github.com/DepthAnything/Depth-Anything-V2"
    ) from exc


# =============================================================================
# LOGGING SETUP
# =============================================================================

logging.basicConfig(
    level   = logging.INFO,
    format  = "[%(asctime)s]  %(levelname)-8s  %(message)s",
    datefmt = "%H:%M:%S",
)
log = logging.getLogger(__name__)


# =============================================================================
# SECTION 1: MODEL INITIALISATION
# =============================================================================

def load_depth_model() -> DepthAnythingV2:
    """
    Instantiate and load the Depth-Anything-V2 model onto the target device.

    The model is set to eval() mode immediately to disable dropout and
    batch-norm running stats, which is mandatory for single-frame inference.

    Returns
    -------
    DepthAnythingV2
        Loaded, eval-mode depth model on ``config.DEVICE``.
    """
    if not os.path.isfile(config.DEPTH_ANYTHING_V2_WEIGHTS):
        raise FileNotFoundError(
            f"Depth-Anything-V2 weights not found at: "
            f"'{config.DEPTH_ANYTHING_V2_WEIGHTS}'\n"
            "Download from: https://github.com/DepthAnything/Depth-Anything-V2"
        )

    log.info(
        "Loading Depth-Anything-V2 (encoder=%s) from '%s' → device='%s' ...",
        config.DEPTH_ANYTHING_V2_ENCODER,
        config.DEPTH_ANYTHING_V2_WEIGHTS,
        config.DEVICE,
    )

    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]}
    }
    model = DepthAnythingV2(**model_configs[config.DEPTH_ANYTHING_V2_ENCODER])
    state = torch.load(
        config.DEPTH_ANYTHING_V2_WEIGHTS,
        map_location=config.DEVICE,
    )
    model.load_state_dict(state)
    model.to(config.DEVICE)
    model.eval()

    log.info("Depth-Anything-V2 ready.")
    return model


def infer_depth(
    model:     DepthAnythingV2,
    frame_bgr: np.ndarray,
) -> np.ndarray:
    """
    Run a single-frame forward pass through Depth-Anything-V2.

    The model's ``infer_image`` convenience method handles internal
    pre-processing (resize, normalise, to-tensor) and returns a float32
    depth map at the original input resolution.

    The raw output range is model-dependent (typically 0–255 or an
    arbitrary positive float), so the result is **always min-max
    normalised** to [0, 1] here.  This guarantees the gating formula
    M × exp(−λ·D) operates on a consistent scale regardless of which
    encoder variant is loaded.

    Parameters
    ----------
    model : DepthAnythingV2
        Loaded, eval-mode depth model.
    frame_bgr : np.ndarray
        BGR uint8 frame, shape (H, W, 3).

    Returns
    -------
    depth_norm : np.ndarray
        Normalised depth map, shape (H, W), float32, values in [0, 1].
        0 = nearest (foreground), 1 = farthest (background).

    Notes
    -----
    Depth-Anything-V2's raw output encodes *disparity* (larger values =
    closer), but for the gating formula we need the inverse convention
    (larger D = farther background).  The map is therefore inverted with
    ``1.0 − depth_norm`` so that:
        D ≈ 0  →  foreground (motion fully preserved)
        D ≈ 1  →  background (motion exponentially suppressed)
    """
    with torch.inference_mode():
        # infer_image() accepts BGR uint8 and returns float32 (H, W)
        raw_depth = model.infer_image(frame_bgr)

    raw_depth = raw_depth.astype(np.float32)

    # Min-max normalise to [0, 1]
    d_min, d_max = raw_depth.min(), raw_depth.max()
    depth_norm = (raw_depth - d_min) / (d_max - d_min + 1e-8)

    # Invert: model outputs disparity (near=high) → convert to depth (far=high)
    depth_norm = 1.0 - depth_norm

    return depth_norm


# =============================================================================
# SECTION 2: VIDEO I/O HELPERS
# =============================================================================

def open_video(path: str) -> tuple[cv2.VideoCapture, int, int, float, int]:
    """
    Open a video file and return the capture object and its metadata.

    Parameters
    ----------
    path : str
        Path to the input video file.

    Returns
    -------
    cap : cv2.VideoCapture
    width, height : int
    fps : float
    total_frames : int

    Raises
    ------
    IOError
        If the file cannot be opened by OpenCV.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: '{path}'")

    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    log.info(
        "Video opened: %s  |  %d×%d  |  %.2f fps  |  %d frames",
        path, width, height, fps, total_frames,
    )
    return cap, width, height, fps, total_frames


# =============================================================================
# SECTION 3: MAIN PROCESSING LOOP
# =============================================================================

def process_video(
    input_path:   str,
    output_path:  str  = "",
    show_display: bool = False,
) -> None:
    """
    Run the full Depth-Gated Temporal Motion Saliency pipeline on a video.

    Processes the video frame-by-frame in a single sequential pass,
    producing a 2×2 diagnostic dashboard per frame that can be displayed
    live and/or written to an output video file.

    Parameters
    ----------
    input_path : str
        Path to the source video file.
    output_path : str, optional
        Path for the output video file (e.g. ``"results/output.mp4"``).
        Pass an empty string to skip video writing.
    show_display : bool, optional
        If True, display the live dashboard in an OpenCV window.
        Useful for development; disable for headless server runs.

    Pipeline Steps (per frame)
    --------------------------
    1. Depth estimation     → normalised depth map D ∈ [0,1]
    2. Optical flow         → magnitude map M
    3. Depth gating         → M_gated = M × exp(−λ·D)
    4. Temporal saliency    → S = α·M' + β·P − γ·R
    5. Automated prompting  → K-Means centroids (K, 2)
    6. SAM segmentation     → binary mask (H, W)
    7. Visualisation        → 2×2 dashboard
    """
    # ── 1. Initialise models and stateful components ─────────────────────────
    log.info("=" * 60)
    log.info("Initialising pipeline components ...")
    log.info("  Device : %s", config.DEVICE)

    depth_model = load_depth_model()
    sam         = SAMPredictor()
    mem_buffer  = TemporalMemoryBuffer(buffer_size=config.BUFFER_SIZE)

    log.info("All models loaded successfully.")
    log.info("=" * 60)

    # ── 2. Open input video ───────────────────────────────────────────────────
    cap, vid_w, vid_h, fps, total_frames = open_video(input_path)

    # ── 3. Initialise output VideoWriter placeholder ──────────────────────────
    video_writer = None

    # ── 4. Per-frame state ────────────────────────────────────────────────────
    frame_prev_gray: np.ndarray | None = None   # grayscale t-1 for optical flow
    frame_idx = 0

    # ── 5. Main loop ──────────────────────────────────────────────────────────
    log.info("Starting processing loop ...")

    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                log.info("End of video reached at frame %d.", frame_idx)
                break

            frame_idx += 1
            t_start = time.perf_counter()

            # ── Progress log every 10 frames ──────────────────────────────────
            if frame_idx % 10 == 0 or frame_idx == 1:
                warm_pct = int(mem_buffer.fill_ratio * 100)
                log.info(
                    "Processing frame %4d / %d  |  buffer: %3d%%  |  %s",
                    frame_idx,
                    total_frames if total_frames > 0 else "?",
                    warm_pct,
                    "WARMING UP" if not mem_buffer.is_warmed_up else "READY",
                )

            # ==================================================================
            # STEP 1: DEPTH ESTIMATION
            # Produce a normalised depth map D ∈ [0,1] where 1=far background.
            # ==================================================================
            depth_map = infer_depth(depth_model, frame_bgr)
            # depth_map: (H, W) float32 ∈ [0, 1]

            # ==================================================================
            # STEP 2: OPTICAL FLOW
            # Convert current frame to grayscale; compute Farneback magnitude.
            # On frame 1, frame_prev_gray is None → returns zero map (safe).
            # ==================================================================
            frame_curr_gray = preprocess_frame(frame_bgr)

            magnitude_map = compute_optical_flow(
                frame_prev = frame_prev_gray,
                frame_curr = frame_curr_gray,
            )
            # magnitude_map: (H, W) float32, raw pixel-displacement magnitudes

            # ==================================================================
            # STEP 3: DEPTH GATING  (Novelty 1)
            # M_gated(x,y) = magnitude(x,y) × exp(−λ · D(x,y))
            # Suppresses background motion; output is normalised to [0,1].
            # ==================================================================
            gated_motion = apply_depth_gating(
                magnitude_map = magnitude_map,
                depth_map     = depth_map,
                lambda_val    = config.LAMBDA_VAL,
            )
            # gated_motion: (H, W) float32 ∈ [0, 1]

            # ==================================================================
            # STEP 4: TEMPORAL SALIENCY  (Novelty 2)
            # Push gated_motion into the rolling buffer, then compute:
            #   S = α·M' + β·P − γ·R
            # NOTE: update() must be called BEFORE get_final_saliency() so that
            # the current frame is included in the history statistics P and R.
            # ==================================================================
            mem_buffer.update(gated_motion)
            saliency_map = mem_buffer.get_final_saliency(
                current_gated_motion = gated_motion,
                alpha = config.ALPHA,
                beta  = config.BETA,
                gamma = config.GAMMA,
            )
            # saliency_map: (H, W) float32 ∈ [0, 1]

            # ==================================================================
            # STEP 5: AUTOMATED PROMPTING
            # Run weighted K-Means on the top-percentile salient pixels to
            # produce K centroid coordinates in SAM's (x, y) format.
            # ==================================================================
            point_coords, _ = get_point_prompts(
                saliency_map = saliency_map,
                num_clusters = config.NUM_CLUSTERS,
                threshold    = config.SALIENCY_THRESHOLD,
                max_samples  = config.MAX_CLUSTERING_SAMPLES,
            )
            # point_coords: (K, 2) float32 or (0, 2) if no salient pixels

            # ==================================================================
            # STEP 6: SAM SEGMENTATION
            # Compute image embedding once, then decode with prompt points.
            # Returns a binary uint8 mask {0, 255}.
            # ==================================================================
            sam.set_image(frame_bgr)                  # encoder pass (once/frame)
            binary_mask = sam.predict_mask(point_coords)
            # binary_mask: (H, W) uint8, 255=foreground, 0=background

            # ==================================================================
            # STEP 7: VISUALISATION
            # Build the 2×2 Professor's Dashboard.
            # ==================================================================
            # 7a. Annotate the original frame with prompt points
            frame_with_points = draw_points(frame_bgr, point_coords)

            # 7b. Blend the SAM mask onto a copy of the original frame
            sam_overlay = overlay_mask(
                frame = frame_bgr,
                mask  = binary_mask,
                color = config.MASK_COLOR,
                alpha = config.MASK_ALPHA,
            )

            # 7c. Compose the 2×2 dashboard
            dashboard = create_comparison_grid(
                frame_original = frame_with_points,
                depth_map      = depth_map,
                saliency_map   = saliency_map,
                sam_overlay    = sam_overlay,
                fill_ratio     = mem_buffer.fill_ratio,
            )

            # ── Display ───────────────────────────────────────────────────────
            if show_display:
                cv2.imshow("Depth-Gated Temporal Motion Saliency", dashboard)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    log.info("User requested quit at frame %d.", frame_idx)
                    break
                elif key == ord("s"):
                    snap_path = f"snapshot_frame_{frame_idx:04d}.jpg"
                    save_frame(dashboard, snap_path)
                    log.info("Snapshot saved → '%s'", snap_path)

            # ── Write to output video ─────────────────────────────────────────
            if output_path and video_writer is None:
                video_writer = make_video_writer(
                    path       = output_path,
                    frame_size = (dashboard.shape[1], dashboard.shape[0]),
                    fps        = fps,
                )
                log.info("Output VideoWriter initialised → '%s'", output_path)

            if video_writer is not None:
                save_frame(dashboard, path="", video_writer=video_writer)

            # ── Timing log ────────────────────────────────────────────────────
            elapsed_ms = (time.perf_counter() - t_start) * 1000
            if frame_idx % 50 == 0:
                log.info("  Frame time: %.1f ms  (~%.1f fps)",
                         elapsed_ms, 1000.0 / (elapsed_ms + 1e-6))

            # ==================================================================
            # FRAME STATE UPDATE
            # Store the current grayscale frame so the next iteration can
            # compute optical flow against it.
            # This MUST be the last operation in the loop body.
            # ==================================================================
            frame_prev_gray = frame_curr_gray

    except KeyboardInterrupt:
        log.warning("Processing interrupted by user (Ctrl+C) at frame %d.",
                    frame_idx)

    finally:
        # ── 6. Resource cleanup (always executed) ─────────────────────────────
        log.info("Releasing resources ...")
        cap.release()
        if video_writer is not None:
            video_writer.release()
            log.info("Output video saved → '%s'", output_path)
        cv2.destroyAllWindows()
        sam.reset_image()
        log.info("Done. Processed %d frames total.", frame_idx)


# =============================================================================
# SECTION 4: CLI ENTRY POINT
# =============================================================================

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog        = "main.py",
        description = "Depth-Gated Temporal Motion Saliency — offline video processor",
        formatter_class = argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",  "-i",
        required = True,
        type     = str,
        help     = "Path to the input video file.",
    )
    parser.add_argument(
        "--output", "-o",
        default  = "",
        type     = str,
        help     = "Path for the output dashboard video (leave blank to skip).",
    )
    parser.add_argument(
        "--show",
        action   = "store_true",
        help     = "Display the live dashboard window during processing.",
    )
    parser.add_argument(
        "--lambda-val",
        type     = float,
        default  = None,
        help     = "Override config.LAMBDA_VAL at runtime (depth decay rate).",
    )
    parser.add_argument(
        "--buffer-size",
        type     = int,
        default  = None,
        help     = "Override config.BUFFER_SIZE at runtime.",
    )
    return parser


def main() -> None:
    """
    Parse CLI arguments, apply any runtime config overrides, and run the
    video processing pipeline.

    Runtime overrides allow quick ablation experiments without editing
    config.py — useful for live demos ("watch what happens when λ goes
    from 2 to 5").
    """
    parser = _build_arg_parser()
    args   = parser.parse_args()

    # ── Apply optional runtime overrides to config ────────────────────────────
    if args.lambda_val is not None:
        log.info("Overriding LAMBDA_VAL: %.2f → %.2f",
                 config.LAMBDA_VAL, args.lambda_val)
        config.LAMBDA_VAL = args.lambda_val

    if args.buffer_size is not None:
        log.info("Overriding BUFFER_SIZE: %d → %d",
                 config.BUFFER_SIZE, args.buffer_size)
        config.BUFFER_SIZE = args.buffer_size

    # ── Input file existence check ────────────────────────────────────────────
    if not os.path.isfile(args.input):
        log.error("Input file not found: '%s'", args.input)
        sys.exit(1)

    # ── Run pipeline ──────────────────────────────────────────────────────────
    process_video(
        input_path   = args.input,
        output_path  = args.output,
        show_display = args.show,
    )


if __name__ == "__main__":
    main()
