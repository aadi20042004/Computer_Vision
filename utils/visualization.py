# =============================================================================
# utils/visualization.py
# Depth-Gated Temporal Motion Saliency with Segment Anything (SAM)
# -----------------------------------------------------------------------------
# Responsibilities:
#   1. Overlay binary SAM masks onto frames with alpha blending.
#   2. Convert raw float saliency maps to colourised heatmaps.
#   3. Annotate frames with K-Means centroid "virtual click" markers.
#   4. Compose a 2×2 "Professor's Dashboard" diagnostic grid.
#   5. Save individual frames or append frames to a VideoWriter.
#
# Dependencies: config.py, OpenCV, NumPy
# Consumed by: main.py (per-frame loop), app.py (Gradio display)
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
# SECTION 1: MASK OVERLAY
# =============================================================================

def overlay_mask(
    frame:  np.ndarray,
    mask:   np.ndarray,
    color:  tuple[int, int, int] = config.MASK_COLOR,
    alpha:  float                = config.MASK_ALPHA,
) -> np.ndarray:
    """
    Alpha-blend a binary segmentation mask onto an BGR frame.

    The blending formula applied to foreground pixels is:

        out(x,y) = (1 − α) · frame(x,y)  +  α · color

    Background pixels (mask == 0) are copied from the original frame
    unchanged.  This preserves underlying texture so the object remains
    identifiable beneath the tinted overlay.

    Parameters
    ----------
    frame : np.ndarray
        Original BGR video frame, shape (H, W, 3), dtype uint8.
    mask : np.ndarray
        Binary segmentation mask, shape (H, W), dtype uint8.
        Pixel value 255 → foreground; 0 → background.
        Produced by ``core/sam_wrapper.SAMPredictor.predict_mask()``.
    color : tuple[int, int, int], optional
        BGR overlay colour.  Default: ``config.MASK_COLOR`` (neon green).
    alpha : float, optional
        Foreground blend weight ∈ [0, 1].
        0.0 → fully transparent (invisible), 1.0 → fully opaque solid fill.
        Default: ``config.MASK_ALPHA``.

    Returns
    -------
    blended : np.ndarray
        BGR output frame, same shape and dtype as ``frame``.
        The original frame is not modified (copy-on-write semantics).
    """
    if frame is None or mask is None:
        return frame

    blended    = frame.copy()
    fore_mask  = mask == 255                               # boolean (H, W)

    # Broadcast the solid colour over the foreground region
    colour_layer                = np.zeros_like(frame)
    colour_layer[fore_mask]     = color                    # BGR fill

    # Alpha blend only where mask is active
    blended[fore_mask] = cv2.addWeighted(
        frame,        1.0 - alpha,
        colour_layer, alpha,
        0.0,
    )[fore_mask]

    return blended


# =============================================================================
# SECTION 2: SALIENCY HEATMAP
# =============================================================================

def get_heatmap(
    saliency_map: np.ndarray,
    colormap:     int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """
    Convert a float saliency map into a BGR colourised heatmap.

    The map is linearly scaled to uint8 [0, 255] and passed through
    OpenCV's ``applyColorMap``.  With COLORMAP_JET:

        Blue  (cold) → low saliency  (background / suppressed regions)
        Green (mid)  → moderate saliency
        Red   (hot)  → high saliency (confident foreground mover)

    Parameters
    ----------
    saliency_map : np.ndarray
        Float saliency map, shape (H, W).  Values need not be pre-normalised;
        the function performs its own min-max stretch so the full colour range
        is always utilised.
    colormap : int, optional
        OpenCV colormap constant.  Default: ``cv2.COLORMAP_JET``.
        Alternatives: ``cv2.COLORMAP_INFERNO``, ``cv2.COLORMAP_TURBO`` for
        perceptually uniform renderings.

    Returns
    -------
    heatmap_bgr : np.ndarray
        Colourised heatmap, shape (H, W, 3), dtype uint8.
    """
    if saliency_map is None or saliency_map.size == 0:
        return np.zeros((1, 1, 3), dtype=np.uint8)

    sal = saliency_map.astype(np.float32)

    # Min-max normalise to [0, 1] with eps guard against flat maps
    s_min, s_max = sal.min(), sal.max()
    sal_norm = (sal - s_min) / (s_max - s_min + 1e-8)

    sal_uint8    = (sal_norm * 255).astype(np.uint8)
    heatmap_bgr  = cv2.applyColorMap(sal_uint8, colormap)

    return heatmap_bgr


# =============================================================================
# SECTION 3: CENTROID / POINT PROMPT VISUALISER
# =============================================================================

def draw_points(
    frame:          np.ndarray,
    points:         np.ndarray,
    radius:         int                  = 8,
    fill_color:     tuple[int, int, int] = (0, 0, 255),    # red (BGR)
    border_color:   tuple[int, int, int] = (255, 255, 255), # white
    border_thickness: int                = 2,
    draw_index:     bool                 = True,
) -> np.ndarray:
    """
    Draw K-Means centroid "virtual click" markers onto a BGR frame.

    Each centroid is rendered as a filled circle (fill_color) surrounded
    by a contrasting border (border_color) for visibility against any
    background.  An optional integer index label is drawn adjacent to
    each marker so individual prompt points can be tracked across frames
    during debugging.

    Parameters
    ----------
    frame : np.ndarray
        BGR frame to annotate, shape (H, W, 3), dtype uint8.
    points : np.ndarray
        SAM prompt coordinates, shape (K, 2), dtype float32.
        Each row is [x, y] in image-space (col, row) format.
        If shape is (0, 2) or the array is None, the frame is
        returned unmodified.
    radius : int, optional
        Circle radius in pixels.  Default: 8.
    fill_color : tuple, optional
        BGR fill colour for the inner circle.  Default: red (0, 0, 255).
    border_color : tuple, optional
        BGR colour for the outer border ring.  Default: white.
    border_thickness : int, optional
        Thickness of the border ring.  Default: 2.
    draw_index : bool, optional
        If True, draw a small numeric index next to each centroid.
        Useful for correlating points with cluster IDs.  Default: True.

    Returns
    -------
    annotated : np.ndarray
        Annotated copy of ``frame``, same shape and dtype.
    """
    if frame is None:
        return frame

    annotated = frame.copy()

    if points is None or len(points) == 0:
        return annotated

    for idx, (x, y) in enumerate(points):
        cx, cy = int(round(float(x))), int(round(float(y)))

        # Outer border ring
        cv2.circle(annotated, (cx, cy),
                   radius + border_thickness, border_color,
                   thickness=border_thickness)

        # Inner filled circle
        cv2.circle(annotated, (cx, cy),
                   radius, fill_color, thickness=-1)

        # Numeric index label
        if draw_index:
            label_pos = (cx + radius + 4, cy - radius)
            cv2.putText(
                annotated, str(idx + 1), label_pos,
                fontFace      = cv2.FONT_HERSHEY_SIMPLEX,
                fontScale     = 0.55,
                color         = (255, 255, 255),
                thickness     = 2,
                lineType      = cv2.LINE_AA,
            )
            cv2.putText(
                annotated, str(idx + 1), label_pos,
                fontFace      = cv2.FONT_HERSHEY_SIMPLEX,
                fontScale     = 0.55,
                color         = (30, 30, 30),
                thickness     = 1,
                lineType      = cv2.LINE_AA,
            )

    return annotated


# =============================================================================
# SECTION 4: PROFESSOR'S DASHBOARD — 2×2 COMPARISON GRID
# =============================================================================

# ── Panel metadata ───────────────────────────────────────────────────────────
# Each tuple: (label_text, label_color_BGR)
_PANEL_META = [
    ("1. Input Frame",       (255, 255, 255)),
    ("2. Depth Priors",      (255, 220,  80)),
    ("3. Temporal Saliency", ( 80, 220, 255)),
    ("4. SAM Output",        ( 80, 255, 120)),
]

# Dashboard chrome colours
_HEADER_BG   = (20, 20, 20)      # near-black header bar behind each label
_BORDER_CLR  = (60, 60, 60)      # subtle grey border between panels
_BORDER_PX   = 2                 # border thickness in pixels


def create_comparison_grid(
    frame_original: np.ndarray,
    depth_map:      np.ndarray,
    saliency_map:   np.ndarray,
    sam_overlay:    np.ndarray,
    cell_width:     int   = config.GRID_CELL_WIDTH,
    grid_scale:     float = config.GRID_SIZE,
    fill_ratio:     float = 0.0,
) -> np.ndarray:
    """
    Compose a labelled 2×2 diagnostic dashboard from four pipeline signals.

    Layout
    ------
    ┌────────────────────┬────────────────────┐
    │  1. Input Frame    │  2. Depth Priors   │
    ├────────────────────┼────────────────────┤
    │  3. Temporal       │  4. SAM Output     │
    │     Saliency       │                    │
    └────────────────────┴────────────────────┘

    Each panel is resized to (cell_width × cell_height) where cell_height is
    derived from the first frame's aspect ratio.  Panels are normalised to
    3-channel BGR uint8 before stitching so mixed input types are handled
    transparently (e.g., a single-channel float depth map).

    Parameters
    ----------
    frame_original : np.ndarray
        Raw BGR input frame, shape (H, W, 3), uint8.
    depth_map : np.ndarray
        Monocular depth map from Depth-Anything-V2.  Accepted formats:
        - Float32  (H, W)   normalised [0,1]  → rendered as COLORMAP_MAGMA
        - Float32  (H, W)   arbitrary range   → auto-normalised
        - uint8    (H, W, 3) BGR              → used directly
    saliency_map : np.ndarray
        Composite saliency map S, shape (H, W), float32, values in [0,1].
        Converted to COLORMAP_JET heatmap for display.
    sam_overlay : np.ndarray
        Final segmentation output: BGR frame with mask blended in,
        shape (H, W, 3), uint8.  Produced by ``overlay_mask()``.
    cell_width : int, optional
        Target width for each of the four cells in pixels.
        Defaults to ``config.GRID_CELL_WIDTH``.
    grid_scale : float, optional
        Global scale multiplier applied after cell sizing.
        1.0 = native, 0.5 = half size, 2.0 = double.
        Defaults to ``config.GRID_SIZE``.
    fill_ratio : float, optional
        Buffer warm-up progress ∈ [0.0, 1.0].  When provided, a thin
        progress bar is drawn at the bottom of the grid to indicate how
        much temporal history has accumulated.  Pass 0.0 to suppress.

    Returns
    -------
    dashboard : np.ndarray
        Composited 2×2 dashboard image, shape (2·H_cell, 2·W_cell, 3),
        dtype uint8.  Ready for ``cv2.imshow``, VideoWriter, or Gradio.
    """
    # ── Determine canonical cell dimensions from the source frame ─────────────
    src_h, src_w = frame_original.shape[:2]
    aspect        = src_h / src_w
    cell_w        = int(cell_width  * grid_scale)
    cell_h        = int(cell_w * aspect)

    # ── Normalise all four panels to BGR uint8 at (cell_h, cell_w) ───────────
    panels_raw = [
        frame_original,
        _depth_to_bgr(depth_map),
        get_heatmap(saliency_map),
        sam_overlay,
    ]

    cells = [_normalise_panel(p, cell_w, cell_h) for p in panels_raw]

    # ── Add header label bar to each cell ─────────────────────────────────────
    labelled = [
        _add_label(cells[i], _PANEL_META[i][0], _PANEL_META[i][1])
        for i in range(4)
    ]

    # ── Stitch into 2×2 grid with thin borders ────────────────────────────────
    top_row    = _hstack_with_border(labelled[0], labelled[1])
    bottom_row = _hstack_with_border(labelled[2], labelled[3])
    dashboard  = _vstack_with_border(top_row, bottom_row)

    # ── Optional buffer warm-up progress bar ─────────────────────────────────
    if fill_ratio > 0.0:
        dashboard = _draw_progress_bar(dashboard, fill_ratio)

    return dashboard


# =============================================================================
# SECTION 5: SAVE UTILITIES
# =============================================================================

def save_frame(
    image:        np.ndarray,
    path:         str,
    video_writer: cv2.VideoWriter | None = None,
) -> None:
    """
    Save a single frame as a JPEG/PNG image file and/or append to a video.

    Parameters
    ----------
    image : np.ndarray
        BGR uint8 image to save.
    path : str
        File-system path for the image export (e.g., ``"output/frame_042.jpg"``).
        The parent directory is created automatically if it does not exist.
        Pass an empty string ``""`` to skip the file write (video-only mode).
    video_writer : cv2.VideoWriter or None, optional
        An open ``cv2.VideoWriter`` instance.  If provided, ``image`` is
        appended as the next frame.  The VideoWriter must already be
        initialised with the correct frame dimensions and FPS by the caller
        (typically in ``main.py``).
        Pass ``None`` to skip video writing (image-only mode).
    """
    if image is None:
        return

    # ── Write image file ──────────────────────────────────────────────────────
    if path:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        cv2.imwrite(path, image)

    # ── Append to video stream ────────────────────────────────────────────────
    if video_writer is not None and video_writer.isOpened():
        # Guard: VideoWriter frame size must match image size
        vw_w = int(video_writer.get(cv2.CAP_PROP_FRAME_WIDTH))
        vw_h = int(video_writer.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if vw_w > 0 and vw_h > 0:
            vw_size = (vw_w, vw_h)
            img_size = (image.shape[1], image.shape[0])
            if vw_size != img_size:
                image = cv2.resize(image, vw_size, interpolation=cv2.INTER_LINEAR)
        video_writer.write(image)


def make_video_writer(
    path:       str,
    frame_size: tuple[int, int],
    fps:        float = 25.0,
    codec:      str   = "mp4v",
) -> cv2.VideoWriter:
    """
    Convenience factory for a ``cv2.VideoWriter``.

    Parameters
    ----------
    path : str
        Output video file path (e.g., ``"output/result.mp4"``).
    frame_size : tuple[int, int]
        (width, height) of each frame — must match the dashboard output.
    fps : float, optional
        Output frames per second.  Default: 25.0.
    codec : str, optional
        FourCC codec string.  Default: ``"mp4v"`` (H.264-compatible).
        Use ``"XVID"`` for ``.avi`` containers.

    Returns
    -------
    cv2.VideoWriter
        An opened VideoWriter instance.  The caller is responsible for
        calling ``.release()`` when processing is complete.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*codec)
    return cv2.VideoWriter(path, fourcc, fps, frame_size)


# =============================================================================
# SECTION 6: PRIVATE LAYOUT HELPERS
# =============================================================================

def _normalise_panel(
    panel: np.ndarray,
    target_w: int,
    target_h: int,
) -> np.ndarray:
    """
    Ensure a panel is BGR uint8 at (target_h, target_w) regardless of its
    original dtype, channel count, or spatial dimensions.

    Conversion rules:
        float (H, W)    → normalise [0,1]→uint8, replicate to 3 channels
        float (H, W, 3) → clip+scale to uint8
        uint8 (H, W)    → replicate to 3 channels
        uint8 (H, W, 3) → used as-is (after resize)
    """
    if panel is None:
        return np.zeros((target_h, target_w, 3), dtype=np.uint8)

    p = panel.copy()

    # ── dtype → uint8 ────────────────────────────────────────────────────────
    if p.dtype != np.uint8:
        p = p.astype(np.float32)
        p_min, p_max = p.min(), p.max()
        p = (p - p_min) / (p_max - p_min + 1e-8)
        p = (p * 255).astype(np.uint8)

    # ── channels → 3 ─────────────────────────────────────────────────────────
    if p.ndim == 2:
        p = cv2.cvtColor(p, cv2.COLOR_GRAY2BGR)
    elif p.ndim == 3 and p.shape[2] == 1:
        p = cv2.cvtColor(p[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif p.ndim == 3 and p.shape[2] == 4:
        p = cv2.cvtColor(p, cv2.COLOR_BGRA2BGR)

    # ── resize to target cell ─────────────────────────────────────────────────
    if (p.shape[1], p.shape[0]) != (target_w, target_h):
        p = cv2.resize(p, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    return p


def _depth_to_bgr(depth_map: np.ndarray) -> np.ndarray:
    """
    Convert a depth map to a BGR COLORMAP_MAGMA rendering.

    Magma (dark purple → yellow-white) is chosen over Jet for depth because
    it is perceptually uniform and clearly separates near (bright) from far
    (dark) regions without the misleading colour banding of Jet.

    If the input is already a 3-channel uint8 array, it is returned as-is.
    """
    if depth_map is None:
        return np.zeros((1, 1, 3), dtype=np.uint8)

    if depth_map.ndim == 3 and depth_map.dtype == np.uint8:
        return depth_map

    d = depth_map.astype(np.float32)
    d_min, d_max = d.min(), d.max()
    d_norm = (d - d_min) / (d_max - d_min + 1e-8)
    d_uint8 = (d_norm * 255).astype(np.uint8)
    return cv2.applyColorMap(d_uint8, cv2.COLORMAP_MAGMA)


def _add_label(
    cell:       np.ndarray,
    text:       str,
    text_color: tuple[int, int, int],
    bar_height: int = 28,
) -> np.ndarray:
    """
    Prepend a dark header bar with a coloured text label above a cell image.

    The bar height is fixed at ``bar_height`` pixels and is drawn directly
    onto a solid dark background for maximum readability in all lighting
    conditions when projected on a screen.

    Returns the vertically concatenated (header + cell) as a new array.
    """
    w = cell.shape[1]
    header = np.full((bar_height, w, 3), _HEADER_BG, dtype=np.uint8)

    cv2.putText(
        header, text, (8, bar_height - 8),
        fontFace  = cv2.FONT_HERSHEY_SIMPLEX,
        fontScale = 0.52,
        color     = text_color,
        thickness = 1,
        lineType  = cv2.LINE_AA,
    )

    return np.vstack([header, cell])


def _hstack_with_border(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Stack two panels side-by-side with a thin vertical divider."""
    border = np.full(
        (left.shape[0], _BORDER_PX, 3), _BORDER_CLR, dtype=np.uint8
    )
    return np.hstack([left, border, right])


def _vstack_with_border(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    """Stack two rows vertically with a thin horizontal divider."""
    border = np.full(
        (_BORDER_PX, top.shape[1], 3), _BORDER_CLR, dtype=np.uint8
    )
    return np.vstack([top, border, bottom])


def _draw_progress_bar(
    dashboard:  np.ndarray,
    fill_ratio: float,
    bar_height: int = 6,
) -> np.ndarray:
    """
    Draw a thin warm-up progress bar along the bottom edge of the dashboard.

    The bar grows from left to right as the temporal buffer fills up.
    Colour transitions green (cold start) → cyan (warming) → white (ready).

    Parameters
    ----------
    dashboard : np.ndarray
        Full dashboard BGR image to annotate (modified in-place for speed).
    fill_ratio : float
        Buffer fill proportion ∈ [0.0, 1.0].
    bar_height : int
        Pixel height of the progress bar strip.  Default: 6.

    Returns
    -------
    dashboard : np.ndarray
        The same array with the progress bar rendered at the bottom.
    """
    h, w = dashboard.shape[:2]
    filled_w = int(w * np.clip(fill_ratio, 0.0, 1.0))

    # Gradient colour: green → cyan → white as fill_ratio approaches 1
    r = int(0   + 255 * fill_ratio)
    g = 255
    b = int(255 * fill_ratio)
    bar_color = (b, g, r)    # BGR

    # Background strip (dark)
    dashboard[h - bar_height:h, :] = (30, 30, 30)

    # Filled portion
    if filled_w > 0:
        dashboard[h - bar_height:h, :filled_w] = bar_color

    # "Buffer" label at the far right
    label = f"Buffer: {int(fill_ratio * 100):3d}%"
    cv2.putText(
        dashboard, label,
        (w - 110, h - 1),
        fontFace  = cv2.FONT_HERSHEY_SIMPLEX,
        fontScale = 0.40,
        color     = (200, 200, 200),
        thickness = 1,
        lineType  = cv2.LINE_AA,
    )

    return dashboard
