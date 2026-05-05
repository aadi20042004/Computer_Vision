# =============================================================================
# core/motion_engine.py
# Depth-Gated Temporal Motion Saliency with Segment Anything (SAM)
# -----------------------------------------------------------------------------
# Responsibilities:
#   1. Compute dense optical flow (Farneback) between consecutive frames.
#   2. Apply depth-gating (Novelty 1) to suppress background motion signals.
#
# Dependencies: config.py, OpenCV, NumPy
# Consumed by: main.py (per-frame loop)
# =============================================================================

import cv2
import numpy as np
import sys
import os

# ---------------------------------------------------------------------------
# Allow imports from the project root regardless of working directory.
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


# =============================================================================
# SECTION 1: PREPROCESSING HELPERS
# =============================================================================

def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """
    Convert an input frame to a single-channel uint8 grayscale image suitable
    for Farneback optical flow computation.

    Parameters
    ----------
    frame : np.ndarray
        Input frame. Accepted formats:
          - BGR  colour  (H, W, 3)  — standard OpenCV imread output
          - BGRA colour  (H, W, 4)  — frame with alpha channel
          - Grayscale    (H, W)     — already single-channel, passed through

    Returns
    -------
    np.ndarray
        Grayscale image of shape (H, W) and dtype uint8.

    Raises
    ------
    ValueError
        If the frame has an unsupported number of channels.
    """
    if frame is None:
        raise ValueError("preprocess_frame received a None frame.")

    if frame.ndim == 2:
        # Already grayscale — ensure correct dtype
        return frame.astype(np.uint8)

    if frame.ndim == 3:
        channels = frame.shape[2]
        if channels == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if channels == 4:
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
        raise ValueError(
            f"Unsupported number of channels: {channels}. Expected 1, 3, or 4."
        )

    raise ValueError(
        f"Unsupported frame ndim: {frame.ndim}. Expected 2 or 3."
    )


def normalize_map(map_2d: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Min-max normalize a 2-D float map to the range [0.0, 1.0].

    A small epsilon prevents division-by-zero on flat (all-identical) maps,
    which can occur on the first frame or in completely static scenes.

    Parameters
    ----------
    map_2d : np.ndarray
        Input array of shape (H, W) with arbitrary float range.
    eps : float, optional
        Stability constant added to the denominator. Default: 1e-8.

    Returns
    -------
    np.ndarray
        Normalized array of shape (H, W), dtype float32, values in [0, 1].
    """
    map_f = map_2d.astype(np.float32)
    min_val = map_f.min()
    max_val = map_f.max()
    return (map_f - min_val) / (max_val - min_val + eps)


# =============================================================================
# SECTION 2: DENSE OPTICAL FLOW (FARNEBACK)
# =============================================================================

def compute_optical_flow(
    frame_prev: np.ndarray,
    frame_curr: np.ndarray,
) -> np.ndarray:
    """
    Compute a dense optical flow magnitude map between two consecutive
    grayscale frames using the Gunnar Farneback algorithm.

    The function handles the **first-frame edge case**: if `frame_prev` is
    None (i.e., no previous frame is available), a zero-filled magnitude map
    matching the dimensions of `frame_curr` is returned so downstream modules
    receive a valid array on the very first iteration.

    Farneback parameters are read from ``config.py`` to maintain a single
    source of truth:
        PYR_SCALE, LEVELS, WINSIZE, ITERATIONS, POLY_N, POLY_SIGMA

    Parameters
    ----------
    frame_prev : np.ndarray or None
        The previous frame (grayscale, uint8, shape (H, W)).
        Pass ``None`` on the very first frame of a video stream.
    frame_curr : np.ndarray
        The current frame (grayscale, uint8, shape (H, W)).

    Returns
    -------
    magnitude_map : np.ndarray
        Per-pixel Euclidean flow magnitude of shape (H, W), dtype float32.
        Values represent the displacement magnitude in pixels per frame.
        The map is **not** normalized here so that the raw scale information
        is preserved for depth-gating; normalization occurs downstream.

    Notes
    -----
    Flow vectors (dx, dy) are decomposed into magnitude via:
        magnitude(x, y) = sqrt(dx² + dy²)
    using ``cv2.cartToPolar``, which is vectorized in C++ and faster than a
    pure NumPy equivalent on large frames.
    """
    # ── Edge case: first frame ──────────────────────────────────────────────
    if frame_prev is None:
        h, w = frame_curr.shape[:2]
        return np.zeros((h, w), dtype=np.float32)

    # ── Compute dense Farneback flow ────────────────────────────────────────
    flow = cv2.calcOpticalFlowFarneback(
        prev       = frame_prev,
        next       = frame_curr,
        flow       = None,
        pyr_scale  = config.PYR_SCALE,
        levels     = config.LEVELS,
        winsize    = config.WINSIZE,
        iterations = config.ITERATIONS,
        poly_n     = config.POLY_N,
        poly_sigma = config.POLY_SIGMA,
        flags      = 0,
    )
    # flow shape: (H, W, 2) — channel 0 = dx, channel 1 = dy

    # ── Decompose into magnitude using cv2.cartToPolar ──────────────────────
    # angleInDegrees=False → angle in radians (not used here, discarded)
    magnitude, _ = cv2.cartToPolar(
        flow[..., 0],   # dx
        flow[..., 1],   # dy
        angleInDegrees=False,
    )

    return magnitude.astype(np.float32)


# =============================================================================
# SECTION 3: DEPTH-GATING (NOVELTY 1)
# =============================================================================

def apply_depth_gating(
    magnitude_map: np.ndarray,
    depth_map: np.ndarray,
    lambda_val: float = config.LAMBDA_VAL,
) -> np.ndarray:
    """
    Apply depth-based exponential decay to the raw optical flow magnitude map.

    **Mathematical formulation (Novelty 1):**

        S_gated(x, y) = M(x, y) × exp(−λ · D(x, y))

    where:
        M(x, y)  — raw optical flow magnitude at pixel (x, y)
        D(x, y)  — normalised monocular depth value ∈ [0, 1],
                   with 0 = near (foreground) and 1 = far (background)
        λ        — decay rate (``config.LAMBDA_VAL``); higher values
                   suppress background motion more aggressively
        S_gated  — depth-gated saliency map ∈ [0, ∞)

    **Intuition:**
        A pixel with D≈0 (very close to the camera) has a gating factor of
        exp(0) = 1.0, so its motion is preserved in full.  A pixel at
        D=1.0 (far background) has a factor of exp(−λ), which shrinks
        toward 0 as λ increases.  This elegantly suppresses swaying trees,
        distant traffic, and camera-shake artefacts in the background.

    The gated map is subsequently **min-max normalised** to [0, 1] so that
    the downstream temporal memory buffer can apply threshold comparisons on
    a stable, comparable scale across diverse video content.

    Parameters
    ----------
    magnitude_map : np.ndarray
        Raw per-pixel flow magnitude, shape (H, W), dtype float32.
        Produced by ``compute_optical_flow``.
    depth_map : np.ndarray
        Normalised monocular depth map, shape (H, W), dtype float32.
        Values must be in [0.0, 1.0] where 1.0 represents the farthest
        background.  Produced by the Depth-Anything-V2 wrapper.
    lambda_val : float, optional
        Exponential decay rate. Defaults to ``config.LAMBDA_VAL``.
        Exposed as a parameter to allow run-time tuning via the Gradio UI.

    Returns
    -------
    gated_saliency : np.ndarray
        Depth-gated, min-max normalised saliency map, shape (H, W),
        dtype float32, values in [0.0, 1.0].

    Raises
    ------
    ValueError
        If ``magnitude_map`` and ``depth_map`` do not share the same (H, W).

    Notes
    -----
    The entire computation is fully vectorised with NumPy; no Python-level
    pixel loops are used.  On a 640×480 frame the operation completes in
    well under 1 ms on a modern CPU.
    """
    # ── Shape validation ────────────────────────────────────────────────────
    if magnitude_map.shape != depth_map.shape:
        raise ValueError(
            f"Shape mismatch: magnitude_map {magnitude_map.shape} vs "
            f"depth_map {depth_map.shape}. Both must be (H, W)."
        )

    # ── Ensure float32 for arithmetic consistency ───────────────────────────
    M = magnitude_map.astype(np.float32)
    D = depth_map.astype(np.float32)

    # ── Clip depth to valid range as a defensive guard ──────────────────────
    # Depth-Anything-V2 should already output [0,1], but floating-point
    # rounding or alternative depth sources may violate this assumption.
    D = np.clip(D, 0.0, 1.0)

    # ── Core gating formula (fully vectorised) ──────────────────────────────
    #   decay_mask(x,y) = exp(−λ · D(x,y))
    #   S_gated(x,y)    = M(x,y) × decay_mask(x,y)
    decay_mask    = np.exp(-lambda_val * D)          # shape (H, W), ∈ (0, 1]
    gated_raw     = M * decay_mask                   # element-wise product

    # ── Normalise to [0, 1] for stable downstream thresholding ──────────────
    gated_saliency = normalize_map(gated_raw)

    return gated_saliency
