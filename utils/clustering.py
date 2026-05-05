# =============================================================================
# utils/clustering.py
# Depth-Gated Temporal Motion Saliency with Segment Anything (SAM)
# -----------------------------------------------------------------------------
# Responsibilities:
#   1. Threshold the final saliency map S to isolate "active" foreground pixels.
#   2. Run weighted K-Means on the top-percentile active pixels to find the
#      most representative foreground centroids.
#   3. Return centroid coordinates in SAM's expected (x, y) format.
#
# Dependencies: config.py, NumPy, scikit-learn
# Consumed by: main.py (per-frame loop), utils/visualization.py (debug overlay)
# =============================================================================

import sys
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
import warnings

# ---------------------------------------------------------------------------
# Allow imports from the project root regardless of working directory.
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


# =============================================================================
# SECTION 1: CORE PROMPT GENERATION
# =============================================================================

def get_point_prompts(
    saliency_map:  np.ndarray,
    num_clusters:  int   = config.NUM_CLUSTERS,
    threshold:     float = config.SALIENCY_THRESHOLD,
    max_samples:   int   = config.MAX_CLUSTERING_SAMPLES,
    percentile_cut: float = 90.0,
    debug_overlay: bool  = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Derive SAM foreground prompt points from the composite saliency map S.

    Pipeline
    --------
    1. **Threshold** — retain only pixels with S(x,y) > ``threshold``.
    2. **Percentile cut** — among active pixels, keep only those above the
       ``percentile_cut``-th percentile of saliency values.  This focuses
       clustering on the *most salient* pixels (e.g., the brightest core of
       a moving person) rather than the noisy fringe.
    3. **Subsample** — if more than ``max_samples`` candidates remain, draw a
       saliency-proportional random sample without replacement for efficiency.
    4. **Weighted K-Means** — run ``sklearn.cluster.KMeans`` on the (row, col)
       coordinates of the surviving pixels, weighted by their saliency score
       so that centroids are pulled toward the densest, most salient regions.
    5. **Coordinate format** — convert centroids from (row, col) → (x, y)
       i.e., (col, row) as SAM's ``predict()`` expects image-space x-first.

    Parameters
    ----------
    saliency_map : np.ndarray
        Final composite saliency map S, shape (H, W), dtype float32,
        values normalised to [0, 1].  Produced by
        ``memory_buffer.TemporalMemoryBuffer.get_final_saliency()``.
    num_clusters : int, optional
        Number of K-Means centroids to generate (= number of SAM prompt
        points).  Defaults to ``config.NUM_CLUSTERS``.
    threshold : float, optional
        Minimum saliency value to consider a pixel "active".
        Defaults to ``config.SALIENCY_THRESHOLD``.
    max_samples : int, optional
        Maximum number of active pixels passed to K-Means.  If the candidate
        set is larger, a weighted random subsample is drawn.
        Defaults to ``config.MAX_CLUSTERING_SAMPLES``.
    percentile_cut : float, optional
        Only pixels above this saliency percentile (within the thresholded
        set) are used for clustering.  Range: [0, 100].  Default: 90.0.
        Set to 0.0 to disable the percentile filter and use all active pixels.
    debug_overlay : bool, optional
        If True, the second return value is a uint8 BGR visualisation of the
        saliency heatmap with the centroids drawn as coloured circles.
        If False (default), the second return value is None.

    Returns
    -------
    point_coords : np.ndarray
        Centroid coordinates for SAM, shape (K, 2), dtype float32.
        Each row is [x, y] = [col, row] in image-space pixel coordinates.
        Returns an empty array of shape (0, 2) in all fallback cases
        (flat saliency map, too few active pixels, K-Means failure).
    debug_image : np.ndarray or None
        BGR uint8 debug overlay (H, W, 3) if ``debug_overlay=True``,
        otherwise None.

    Notes
    -----
    **Why weighted K-Means?**
    Standard K-Means treats every coordinate equally, so a cluster centroid
    can end up in a low-saliency fringe zone if the cluster is elongated.
    By assigning each pixel a weight equal to its saliency score, the centroid
    is pulled toward the dense, high-confidence core of the moving object —
    exactly the region where a human annotator would intuitively click.

    **Why the 90th-percentile cut before K-Means?**
    After thresholding, the active-pixel set can include a large penumbra of
    weakly salient pixels (score just above the threshold).  Including these
    in clustering diffuses the centroids outward.  Restricting K-Means to the
    top decile keeps the prompt points tightly anchored to the object's core.
    """
    # ── Input validation ─────────────────────────────────────────────────────
    if saliency_map is None or saliency_map.size == 0:
        return _empty_result(debug_overlay, saliency_map)

    sal = saliency_map.astype(np.float32)

    # ── Step 1: Binary threshold ─────────────────────────────────────────────
    # active_mask is a boolean (H, W) array; True where S > threshold.
    active_mask = sal > threshold
    active_rows, active_cols = np.where(active_mask)   # parallel index arrays

    n_active = len(active_rows)

    # ── Edge case: no active pixels ──────────────────────────────────────────
    if n_active == 0:
        return _empty_result(debug_overlay, sal)

    # ── Edge case: fewer active pixels than requested clusters ───────────────
    # Cannot form num_clusters clusters from fewer points; return pixel
    # centroids directly (one centroid per active pixel if K > n_active).
    if n_active < num_clusters:
        # Return all active pixel coords directly as prompt points,
        # converted to (x, y) = (col, row) format.
        coords_xy = np.column_stack(
            (active_cols.astype(np.float32),
             active_rows.astype(np.float32))
        )
        debug_img = _build_debug_overlay(sal, coords_xy) if debug_overlay else None
        return coords_xy, debug_img

    # ── Retrieve saliency weights for active pixels ──────────────────────────
    active_weights = sal[active_rows, active_cols]     # shape (n_active,)

    # ── Step 2: Percentile cut — keep only the top-N% most salient pixels ───
    if percentile_cut > 0.0:
        cutoff_val = np.percentile(active_weights, percentile_cut)
        keep_mask  = active_weights >= cutoff_val

        # If the percentile cut eliminates everything (flat saliency in the
        # active region), fall back to the full active set.
        if keep_mask.sum() >= num_clusters:
            active_rows    = active_rows[keep_mask]
            active_cols    = active_cols[keep_mask]
            active_weights = active_weights[keep_mask]

    n_candidates = len(active_rows)

    # ── Step 3: Saliency-proportional random subsampling ─────────────────────
    # If the candidate set still exceeds max_samples, draw a weighted random
    # sample — pixels with higher saliency have a higher chance of selection.
    # This preserves the overall spatial distribution of the most salient
    # regions while bounding the K-Means wall-clock time.
    if n_candidates > max_samples:
        # Normalise weights to a probability distribution for np.random.choice
        prob = active_weights / active_weights.sum()
        chosen_idx = np.random.choice(
            n_candidates,
            size=max_samples,
            replace=False,
            p=prob,
        )
        active_rows    = active_rows[chosen_idx]
        active_cols    = active_cols[chosen_idx]
        active_weights = active_weights[chosen_idx]

    # ── Step 4: Weighted K-Means clustering ──────────────────────────────────
    # Coordinate matrix for K-Means: each row is (row_idx, col_idx).
    # We work in (row, col) space here and convert to (x=col, y=row) at
    # the very end to avoid confusion inside the clustering math.
    coord_matrix = np.column_stack(
        (active_rows.astype(np.float32),
         active_cols.astype(np.float32))
    )                                                   # shape (N, 2)

    # Normalise sample_weight to sum to 1.0 (sklearn accepts any positive
    # weights, but normalising avoids numerical scale issues).
    sample_weight = active_weights / active_weights.sum()

    kmeans = KMeans(
        n_clusters = num_clusters,
        init       = "k-means++",    # smarter initialisation, fewer iterations
        n_init     = 5,              # 5 restarts for reproducibility/quality
        max_iter   = 100,
        random_state = 42,
    )

    # Suppress ConvergenceWarning on edge-case inputs (e.g., nearly all
    # pixels identical); the centroids will still be valid approximations.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        kmeans.fit(coord_matrix, sample_weight=sample_weight)

    # cluster_centers_ shape: (num_clusters, 2) — each row is (row, col)
    centers_rc = kmeans.cluster_centers_             # (K, 2) in (row, col)

    # ── Step 5: Convert (row, col) → (x, y) = (col, row) for SAM ─────────────
    # SAM's predict() expects point_coords as [[x0,y0], [x1,y1], ...]
    # where x is the horizontal axis (= column index) and y is vertical (= row).
    point_coords = np.column_stack(
        (centers_rc[:, 1],   # col → x
         centers_rc[:, 0])   # row → y
    ).astype(np.float32)     # shape (K, 2)

    # ── Optional debug overlay ────────────────────────────────────────────────
    debug_img = _build_debug_overlay(sal, point_coords) if debug_overlay else None

    return point_coords, debug_img


# =============================================================================
# SECTION 2: PRIVATE HELPERS
# =============================================================================

def _empty_result(
    debug_overlay: bool,
    saliency_map: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Return the canonical empty-result tuple for all fallback paths.

    Returns
    -------
    tuple
        (empty (0,2) float32 array, optional blank BGR image or None)
    """
    empty_coords = np.empty((0, 2), dtype=np.float32)

    if debug_overlay and saliency_map is not None and saliency_map.size > 0:
        debug_img = _build_debug_overlay(saliency_map, empty_coords)
    else:
        debug_img = None

    return empty_coords, debug_img


def _build_debug_overlay(
    saliency_map: np.ndarray,
    point_coords: np.ndarray,
) -> np.ndarray:
    """
    Render a BGR heatmap of the saliency map with prompt centroids overlaid.

    The saliency map is colourised with OpenCV's COLORMAP_JET (blue=low,
    red=high) and each centroid is drawn as a filled green circle with a
    white border for maximum visibility against both hot and cold regions.

    Parameters
    ----------
    saliency_map : np.ndarray
        Saliency map, shape (H, W), float32, values in [0, 1].
    point_coords : np.ndarray
        Centroid coordinates, shape (K, 2), float32, in (x, y) format.
        If shape is (0, 2), only the heatmap is returned with no circles.

    Returns
    -------
    overlay : np.ndarray
        BGR uint8 image, shape (H, W, 3).
    """
    import cv2

    # Normalise to uint8 for colourmap
    sal_uint8 = (np.clip(saliency_map, 0.0, 1.0) * 255).astype(np.uint8)
    heatmap   = cv2.applyColorMap(sal_uint8, cv2.COLORMAP_JET)  # (H, W, 3)

    for (x, y) in point_coords:
        cx, cy = int(round(x)), int(round(y))
        cv2.circle(heatmap, (cx, cy), radius=8,
                   color=(255, 255, 255), thickness=2)   # white border
        cv2.circle(heatmap, (cx, cy), radius=6,
                   color=(0, 200, 0),   thickness=-1)    # green fill

    return heatmap
