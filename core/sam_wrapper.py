# =============================================================================
# core/sam_wrapper.py
# Depth-Gated Temporal Motion Saliency with Segment Anything (SAM)
# -----------------------------------------------------------------------------
# Responsibilities:
#   1. Load and initialise the MobileSAM model on the correct compute device.
#   2. Accept K-Means centroid coordinates as foreground prompts.
#   3. Run SAM inference and return a clean binary segmentation mask.
#
# Dependencies: config.py, mobile_sam, PyTorch, NumPy, OpenCV
# Consumed by: main.py (per-frame loop)
#
# ── How SAM's "Promptable" Design Enables Zero-Shot Video Segmentation ───────
#
# The Segment Anything Model (SAM) separates the pipeline into two stages:
#
#   Stage 1 — Image Encoding:
#       A heavyweight Vision Transformer (ViT) encoder converts the full
#       image into a dense feature embedding (a 256-channel spatial map).
#       This is the expensive step (~90% of inference time).
#
#   Stage 2 — Prompt-Conditioned Decoding:
#       A lightweight mask decoder accepts sparse prompts (points, boxes,
#       or text) and conditions on the pre-computed embedding to produce
#       masks in milliseconds.  The decoder can be run MULTIPLE TIMES on
#       the same embedding with different prompts at near-zero additional cost.
#
# In this system we exploit Stage 1's cost-amortisation:
#   • The image embedding is computed ONCE per frame and cached by SAM's
#     SamPredictor via ``predictor.set_image()``.
#   • The prompt points (K-Means centroids of the saliency map) are generated
#     by utils/clustering.py and passed as foreground clicks (label=1).
#   • SAM's decoder segments whatever foreground object the saliency pipeline
#     has identified — with ZERO task-specific training.
#
# This turns SAM into a "smart paint-fill" that respects object boundaries,
# upgrading noisy pixel-level saliency blobs into clean, crisp instance masks.
# =============================================================================

import os
import sys

import cv2
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Allow imports from the project root regardless of working directory.
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

# ---------------------------------------------------------------------------
# MobileSAM import — the mobile_sam package mirrors the original SAM API
# exactly; only the registry key ("vit_t") and weight file differ.
# Install via: pip install git+https://github.com/ChaoningZhang/MobileSAM.git
# ---------------------------------------------------------------------------
try:
    from mobile_sam import sam_model_registry, SamPredictor
except ImportError as e:
    raise ImportError(
        "MobileSAM is not installed. "
        "Run: pip install git+https://github.com/ChaoningZhang/MobileSAM.git"
    ) from e


class SAMPredictor:
    """
    A stateful wrapper around MobileSAM's SamPredictor for per-frame,
    prompt-driven zero-shot video segmentation.

    The class is designed to be initialised **once** in ``main.py`` and
    reused across every frame of the video loop.  SAM's image embedding is
    cached by the underlying ``SamPredictor`` after each ``set_image()`` call
    and is invalidated automatically when ``set_image()`` is called again on
    the next frame — ensuring the heavyweight encoder runs exactly once per
    frame regardless of how many prompt points are passed to the decoder.

    Parameters
    ----------
    weights_path : str, optional
        File-system path to the MobileSAM ``.pt`` weight file.
        Defaults to ``config.MOBILE_SAM_WEIGHTS``.
    model_type : str, optional
        SAM registry key identifying the architecture variant.
        Must match the weights file.  MobileSAM uses ``"vit_t"``.
        Defaults to ``config.SAM_MODEL_TYPE``.
    device : str, optional
        Torch device string (``"cuda"``, ``"mps"``, or ``"cpu"``).
        Defaults to ``config.DEVICE``.

    Attributes
    ----------
    device : str
        Active compute device.
    predictor : mobile_sam.SamPredictor
        The underlying SAM predictor instance with cached image state.
    _image_set : bool
        Internal flag; True once ``set_image()`` has been called for the
        current frame.  Prevents accidental inference before embedding.
    """

    def __init__(
        self,
        weights_path: str = config.MOBILE_SAM_WEIGHTS,
        model_type:   str = config.SAM_MODEL_TYPE,
        device:       str = config.DEVICE,
    ):
        self.device    = device
        self._image_set = False

        # ── Weights existence check ──────────────────────────────────────────
        if not os.path.isfile(weights_path):
            raise FileNotFoundError(
                f"MobileSAM weights not found at: '{weights_path}'\n"
                "Download from: https://github.com/ChaoningZhang/MobileSAM"
            )

        # ── Load model from registry and move to target device ───────────────
        print(f"[SAMPredictor] Loading MobileSAM ({model_type}) "
              f"from '{weights_path}' → device='{device}' ...")

        sam_model = sam_model_registry[model_type](checkpoint=weights_path)
        sam_model.to(device=device)
        sam_model.eval()

        self.predictor = SamPredictor(sam_model)

        print(f"[SAMPredictor] Model ready.")

    # =========================================================================
    # PUBLIC API
    # =========================================================================

    def set_image(self, frame_bgr: np.ndarray) -> None:
        """
        Compute and cache the SAM image embedding for the current frame.

        This method wraps the expensive ViT encoder pass.  It **must** be
        called once per frame *before* ``predict_mask()``.  Calling it again
        on the same frame is a no-op overhead — SAM's predictor internally
        stores the embedding until the next ``set_image()`` call.

        Parameters
        ----------
        frame_bgr : np.ndarray
            The current video frame in OpenCV's native BGR format,
            shape (H, W, 3), dtype uint8.
            The conversion to RGB is handled internally before passing to SAM.

        Notes
        -----
        SAM's SamPredictor expects an RGB uint8 image (H, W, 3).  OpenCV
        reads and stores frames as BGR by default, so a channel swap is
        mandatory here.  Failing to convert is a silent error — SAM will
        process the image but produce colour-channel-mismatched embeddings,
        leading to degraded mask quality with no runtime exception.
        """
        # ── BGR → RGB colour channel swap ────────────────────────────────────
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # ── Feed to SAM encoder (caches embedding internally) ────────────────
        self.predictor.set_image(frame_rgb)
        self._image_set = True

    def predict_mask(
        self,
        point_coords: np.ndarray,
    ) -> np.ndarray:
        """
        Generate a binary segmentation mask from foreground prompt points.

        Uses the embedding cached by the most recent ``set_image()`` call.
        SAM's decoder is queried with ``point_coords`` labelled as foreground
        (positive) prompts.  Among the three candidate masks SAM returns, the
        one with the **highest predicted IoU score** (SAM's internal quality
        estimate) is selected and binarised.

        **Zero-shot prompting contract:**
        Each point is a K-Means centroid of high-saliency pixels; it
        represents the estimated geometric centre of a moving foreground
        object.  SAM treats it as a user "click" and grows a mask that covers
        the full object — even parts of the object with low saliency — by
        relying on its learned boundary-awareness from SA-1B training data.

        Parameters
        ----------
        point_coords : np.ndarray
            Array of (x, y) pixel coordinates, shape (K, 2), dtype float32
            or int.  Produced by ``utils/clustering.py``.
            If the array is empty or None, a blank (all-zero) mask is returned
            immediately without running SAM inference.

        Returns
        -------
        binary_mask : np.ndarray
            Binary segmentation mask, shape (H, W), dtype uint8.
            Pixel value 255 → foreground (segmented object).
            Pixel value   0 → background.
            Resolution matches the frame passed to the most recent
            ``set_image()`` call.

        Raises
        ------
        RuntimeError
            If ``predict_mask`` is called before ``set_image`` on the
            current frame.

        Notes
        -----
        SAM always returns exactly 3 masks per call (one per "ambiguity
        level": whole-object, part, sub-part).  We select the mask with the
        highest ``iou_predictions`` score rather than, e.g., largest area,
        because SAM's internal IoU predictor is calibrated on a large corpus
        and tends to pick the semantically correct granularity level for
        natural images.
        """
        # ── Guard: embedding must exist ──────────────────────────────────────
        if not self._image_set:
            raise RuntimeError(
                "predict_mask() called before set_image(). "
                "Call set_image(frame_bgr) first to compute the embedding."
            )

        # ── Guard: empty or None point set → return blank mask ───────────────
        if point_coords is None or len(point_coords) == 0:
            # Retrieve frame dimensions from the cached embedding features
            h, w = self._get_cached_frame_size()
            return np.zeros((h, w), dtype=np.uint8)

        # ── Prepare prompt arrays ─────────────────────────────────────────────
        # point_coords: (K, 2) array of [x, y] pairs
        # point_labels: (K,)   array of 1s = all foreground prompts
        coords = np.array(point_coords, dtype=np.float32)        # (K, 2)
        labels = np.full(len(coords), config.SAM_POINT_LABEL,
                         dtype=np.int32)                          # (K,)

        # ── SAM inference ────────────────────────────────────────────────────
        # Returns:
        #   masks         → (3, H, W) boolean array — 3 candidate masks
        #   iou_preds     → (3,)       predicted IoU quality per mask
        #   low_res_logits→ (3, 256, 256) low-res logits (not used here)
        with torch.inference_mode():
            masks, iou_preds, _ = self.predictor.predict(
                point_coords      = coords,
                point_labels      = labels,
                multimask_output  = True,   # always request all 3 masks
            )

        # ── Select the best mask by highest predicted IoU ─────────────────────
        best_idx   = int(np.argmax(iou_preds))      # scalar index ∈ {0, 1, 2}
        best_mask  = masks[best_idx]                 # (H, W) boolean

        # ── Binarise: boolean → uint8 {0, 255} ───────────────────────────────
        binary_mask = (best_mask.astype(np.uint8)) * 255

        return binary_mask

    def reset_image(self) -> None:
        """
        Invalidate the cached image embedding.

        Call this at the end of each video to release the stored tensor state
        inside the predictor and avoid stale embeddings if the input
        resolution changes between videos in the Gradio UI.
        """
        self.predictor.reset_image()
        self._image_set = False

    # =========================================================================
    # PRIVATE HELPERS
    # =========================================================================

    def _get_cached_frame_size(self) -> tuple[int, int]:
        """
        Retrieve (H, W) from SAM's internally stored original image size.

        SAM's SamPredictor stores ``original_size`` after ``set_image()``.
        This avoids needing to keep a separate frame-size variable in this
        class, and is used only when returning blank masks for empty prompts.

        Returns
        -------
        tuple[int, int]
            (height, width) of the image passed to the most recent
            ``set_image()`` call.
        """
        if hasattr(self.predictor, "original_size"):
            return self.predictor.original_size   # (H, W)
        # Fallback — should never be reached if set_image was called
        return (480, 640)

    def __repr__(self) -> str:
        return (
            f"SAMPredictor("
            f"model_type='{config.SAM_MODEL_TYPE}', "
            f"device='{self.device}', "
            f"image_set={self._image_set})"
        )
