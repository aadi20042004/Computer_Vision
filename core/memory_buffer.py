# =============================================================================
# core/memory_buffer.py
# Depth-Gated Temporal Motion Saliency with Segment Anything (SAM)
# -----------------------------------------------------------------------------
# Responsibilities:
#   1. Maintain a rolling FIFO buffer of the last N gated motion maps.
#   2. Compute Persistence (P) and Randomness (R) from the buffer history.
#   3. Fuse current motion with history into a single composite saliency score S.
#
# Dependencies: config.py, NumPy, collections
# Consumed by: main.py (per-frame loop)
# =============================================================================

import numpy as np
from collections import deque
import sys
import os

# ---------------------------------------------------------------------------
# Allow imports from the project root regardless of working directory.
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


class TemporalMemoryBuffer:
    """
    A stateful, frame-by-frame temporal memory store for depth-gated motion maps.

    This class implements **Novelty 2** of the Depth-Gated Temporal Motion
    Saliency system.  By accumulating a short history of gated saliency maps,
    it distinguishes between:

      - **Persistent movers**  (e.g., a walking person, a vehicle):
        pixels that show sustained, consistent motion across many frames.
        Captured by the Persistence term P.

      - **Random flickerers**  (e.g., leaves, water reflections, sensor noise):
        pixels that show erratic, high-variance motion direction or magnitude.
        Captured and *penalised* by the Randomness term R.

    The composite saliency score per pixel is:

        S(x, y) = α · M'(x, y)  +  β · P(x, y)  −  γ · R(x, y)

    where:
        M'  — current depth-gated motion map (immediate signal)
        P   — pixel-wise mean of the buffer  (temporal persistence reward)
        R   — pixel-wise std-dev of the buffer (temporal noise penalty)
        α, β, γ — weighting coefficients from config.py

    Attributes
    ----------
    buffer_size : int
        Maximum number of frames retained in the deque.
    _buffer : collections.deque
        FIFO store of gated motion maps, each of shape (H, W).
    _frame_shape : tuple or None
        (H, W) of the maps stored; set on the first call to ``update``.
    """

    def __init__(self, buffer_size: int = config.BUFFER_SIZE):
        """
        Initialise the temporal memory buffer.

        Parameters
        ----------
        buffer_size : int, optional
            Number of past gated motion maps to retain.
            Defaults to ``config.BUFFER_SIZE``.
        """
        self.buffer_size  = buffer_size
        self._buffer      = deque(maxlen=buffer_size)
        self._frame_shape = None   # resolved on first update()

    # =========================================================================
    # PUBLIC API
    # =========================================================================

    def update(self, new_gated_motion: np.ndarray) -> None:
        """
        Push a new depth-gated motion map into the rolling buffer.

        When the deque reaches ``buffer_size`` entries the oldest map is
        automatically evicted (``deque(maxlen=N)`` semantics), so no explicit
        trimming is needed.

        Parameters
        ----------
        new_gated_motion : np.ndarray
            Depth-gated saliency map for the current frame, shape (H, W),
            dtype float32, values in [0, 1].
            Produced by ``motion_engine.apply_depth_gating``.

        Raises
        ------
        ValueError
            If the incoming map's spatial dimensions differ from those of
            maps already stored in the buffer — guards against mid-stream
            resolution changes (e.g., Gradio re-encoding a video).
        """
        incoming_shape = new_gated_motion.shape[:2]

        # ── First-frame initialisation ───────────────────────────────────────
        if self._frame_shape is None:
            self._frame_shape = incoming_shape

        # ── Consistency guard ────────────────────────────────────────────────
        elif incoming_shape != self._frame_shape:
            raise ValueError(
                f"Frame shape mismatch: buffer holds ({self._frame_shape}) "
                f"but received ({incoming_shape}). "
                "Call reset() before changing input resolution."
            )

        self._buffer.append(new_gated_motion.astype(np.float32))

    def get_final_saliency(
        self,
        current_gated_motion: np.ndarray,
        alpha: float = config.ALPHA,
        beta:  float = config.BETA,
        gamma: float = config.GAMMA,
    ) -> np.ndarray:
        """
        Compute the composite temporal saliency score for the current frame.

        **Formula (Novelty 2):**

            S = α · M'  +  β · P  −  γ · R

        **Cold-start behaviour:**
        The buffer may contain fewer than ``buffer_size`` frames during the
        initial ramp-up phase (frames 1 through N-1).  The statistics P and R
        are computed over *however many frames are currently available*, so
        the method always returns a valid map.  At frame 1 (single entry in
        the buffer) R collapses to zero (std-dev of one sample = 0) and P
        equals M', which is the correct and safe degenerate case.

        Parameters
        ----------
        current_gated_motion : np.ndarray
            Depth-gated saliency map for the current frame, shape (H, W),
            dtype float32, values in [0, 1].
            This is M' in the formula.  It is the *same* map that was (or
            will be) passed to ``update()`` — call ``update`` first so that
            the current frame is included in the history.
        alpha : float, optional
            Weight for the current motion term M'. Default: config.ALPHA.
        beta : float, optional
            Weight for the Persistence term P. Default: config.BETA.
        gamma : float, optional
            Weight for the Randomness penalty term R. Default: config.GAMMA.

        Returns
        -------
        saliency : np.ndarray
            Composite saliency map, shape (H, W), dtype float32.
            Values are clipped to [0, 1] after fusion.

        Notes
        -----
        Negative saliency has no physical meaning; np.clip(S, 0, 1) ensures
        the output remains in a consistent range for downstream thresholding
        in ``utils/clustering.py``.
        """
        # ── Cold-start fallback: buffer completely empty ─────────────────────
        # This can happen if get_final_saliency is called before any update().
        if len(self._buffer) == 0:
            return np.clip(
                current_gated_motion.astype(np.float32), 0.0, 1.0
            )

        # ── Stack buffer into a 3-D array: shape (T, H, W) ──────────────────
        # T = number of frames currently in the buffer (≤ buffer_size).
        buffer_stack = np.stack(list(self._buffer), axis=0)  # (T, H, W)

        # ── Persistence P: pixel-wise temporal mean ──────────────────────────
        #
        # P(x, y) = (1/T) Σ_t  buffer[t, x, y]
        #
        # Intuition:
        #   A pixel that moves consistently in *every* buffered frame will
        #   have P close to its average motion magnitude.  A pixel that moves
        #   only occasionally will have a diluted P score.  This rewards
        #   objects with a continuous, reliable motion history and is the
        #   primary signal distinguishing a walking pedestrian (high P) from
        #   a momentarily displaced leaf (low P).
        P = np.mean(buffer_stack, axis=0)       # shape (H, W)

        # ── Randomness R: pixel-wise temporal standard deviation ─────────────
        #
        # R(x, y) = std_t( buffer[t, x, y] )
        #
        # Intuition:
        #   High standard deviation means the pixel's motion magnitude is
        #   highly variable across frames — it "blinks" in and out of motion.
        #   Leaves blowing in the wind, water surface glints, and sensor noise
        #   all produce localised motion that switches on/off erratically,
        #   yielding large R.  A smoothly translating rigid object (vehicle,
        #   person) produces motion that is stable across frames → low R.
        #
        # ddof=0: population std-dev (consistent with mean over T frames).
        # When T=1, np.std returns 0.0 (no variance in a single sample),
        # which is the correct cold-start behaviour — R contributes nothing
        # on the very first frame so the score is dominated by α·M'.
        R = np.std(buffer_stack, axis=0, ddof=0)  # shape (H, W)

        # ── Composite saliency S ─────────────────────────────────────────────
        M_prime = current_gated_motion.astype(np.float32)

        S = alpha * M_prime + beta * P - gamma * R

        # ── Clip to [0, 1] ───────────────────────────────────────────────────
        # Negative values arise when R dominates (flickering pixel penalised
        # below zero).  Clipping keeps the range consistent for downstream
        # threshold comparisons in clustering.py.
        saliency = np.clip(S, 0.0, 1.0)

        return saliency

    def reset(self) -> None:
        """
        Clear the buffer and reset the stored frame shape.

        Call this when processing a new video, or when the input resolution
        changes, to avoid shape-mismatch errors on the next ``update()``.
        """
        self._buffer.clear()
        self._frame_shape = None

    # =========================================================================
    # DIAGNOSTICS / PROPERTIES
    # =========================================================================

    @property
    def is_warmed_up(self) -> bool:
        """
        True once the buffer contains at least ``buffer_size`` frames.

        Useful for ``main.py`` to optionally suppress output during the
        cold-start ramp-up phase (frames 1 through N-1) if desired.
        """
        return len(self._buffer) == self.buffer_size

    @property
    def fill_ratio(self) -> float:
        """
        Fraction of the buffer that is currently populated, in [0.0, 1.0].

        A value of 1.0 indicates the buffer is fully warmed up.
        Useful for displaying a "buffer fill" progress indicator in the
        Gradio UI or the professor's dashboard.
        """
        return len(self._buffer) / self.buffer_size

    @property
    def current_persistence(self) -> np.ndarray | None:
        """
        Return the current Persistence map P without computing the full S score.

        Returns None if the buffer is empty.  Intended for the visualization
        dashboard in ``utils/visualization.py``.
        """
        if len(self._buffer) == 0:
            return None
        return np.mean(np.stack(list(self._buffer), axis=0), axis=0)

    @property
    def current_randomness(self) -> np.ndarray | None:
        """
        Return the current Randomness map R without computing the full S score.

        Returns None if the buffer is empty.  Intended for the visualization
        dashboard in ``utils/visualization.py``.
        """
        if len(self._buffer) == 0:
            return None
        return np.std(np.stack(list(self._buffer), axis=0), axis=0, ddof=0)

    def __len__(self) -> int:
        """Return the number of frames currently stored in the buffer."""
        return len(self._buffer)

    def __repr__(self) -> str:
        return (
            f"TemporalMemoryBuffer("
            f"buffer_size={self.buffer_size}, "
            f"filled={len(self._buffer)}, "
            f"warmed_up={self.is_warmed_up})"
        )
