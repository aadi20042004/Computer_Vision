# =============================================================================
# config.py
# Depth-Gated Temporal Motion Saliency with Segment Anything (SAM)
# -----------------------------------------------------------------------------
# Central configuration file. All hyperparameters, model paths, and global
# settings live here. No magic numbers should appear in any other module.
# =============================================================================

import torch

# =============================================================================
# SECTION 1: GLOBAL DEVICE SETTINGS
# =============================================================================

# Auto-detect the best available compute device:
#   1. CUDA  → NVIDIA GPU
#   2. MPS   → Apple Silicon (M1/M2/M3)
#   3. CPU   → Fallback
if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

# =============================================================================
# SECTION 2: MODEL PATHS & IDENTIFIERS
# =============================================================================

# Path to MobileSAM pre-trained weights (.pth file).
# Download from: https://github.com/ChaoningZhang/MobileSAM
MOBILE_SAM_WEIGHTS        = "weights/mobile_sam.pt"

# SAM model type string — must match the architecture of the weights above.
# MobileSAM uses the lightweight ViT-Tiny backbone.
SAM_MODEL_TYPE            = "vit_t"

# Path to Depth-Anything-V2 pre-trained weights (.pth file).
# Download from: https://github.com/DepthAnything/Depth-Anything-V2
# Recommended variant: DepthAnything-V2-Small for real-time performance.
DEPTH_ANYTHING_V2_WEIGHTS = "weights/depth_anything_v2_vits.pth"

# Depth-Anything-V2 encoder variant — must match the weights file above.
# Options: "vits" (Small) | "vitb" (Base) | "vitl" (Large)
DEPTH_ANYTHING_V2_ENCODER = "vits"

# =============================================================================
# SECTION 3: NOVELTY 1 — DEPTH-GATING (Exponential Decay)
# =============================================================================
# The depth-gated motion signal is computed as:
#
#   M_gated(x, y) = M_raw(x, y) * exp(-LAMBDA_VAL * D_norm(x, y))
#
# where D_norm is the normalized depth map in [0, 1], with 1 = far background.
# Higher LAMBDA_VAL → more aggressive suppression of background motion.
# -----------------------------------------------------------------------------

LAMBDA_VAL = 2.0          # Exponential decay factor (float, recommended: 1.5–4.0)

# =============================================================================
# SECTION 4: OPTICAL FLOW — FARNEBACK PARAMETERS
# =============================================================================
# Used in: cv2.calcOpticalFlowFarneback(prev, next, None,
#              PYR_SCALE, LEVELS, WINSIZE, ITERATIONS,
#              POLY_N, POLY_SIGMA, 0)
# See OpenCV docs for detailed parameter semantics.
# -----------------------------------------------------------------------------

PYR_SCALE  = 0.5          # Image scale for pyramid construction (<1 = downscale)
LEVELS     = 3            # Number of pyramid levels
WINSIZE    = 15           # Averaging window size (larger = smoother, slower)
ITERATIONS = 3            # Iterations per pyramid level
POLY_N     = 5            # Pixel neighbourhood size for polynomial expansion (5 or 7)
POLY_SIGMA = 1.2          # Std. deviation of Gaussian for polynomial smoothing

# =============================================================================
# SECTION 5: NOVELTY 2 — TEMPORAL MEMORY BUFFER
# =============================================================================
# The composite saliency score per pixel is:
#
#   S(x, y) = ALPHA * M'(x, y)  +  BETA * P(x, y)  -  GAMMA * R(x, y)
#
# where:
#   M'(x, y)  = depth-gated motion magnitude (current frame)
#   P(x, y)   = Persistence  — fraction of buffer frames with motion > threshold
#   R(x, y)   = Randomness   — circular std-dev of motion directions in buffer
#
# Tuning guidance:
#   • Increase BETA  to reward objects with a long, consistent motion history.
#   • Increase GAMMA to more aggressively suppress flickering / foliage noise.
#   • Increase ALPHA to react faster to sudden new motion.
# -----------------------------------------------------------------------------

BUFFER_SIZE = 10          # Number of past frames stored in the temporal buffer

# Composite saliency weights (must collectively make S ∈ a workable [0,1] range)
ALPHA = 0.4               # Weight for current depth-gated motion M'
BETA  = 0.5               # Weight for temporal Persistence P
GAMMA = 0.3               # Weight for temporal Randomness R (penalises noise)

# =============================================================================
# SECTION 6: CLUSTERING & SAM PROMPTING
# =============================================================================
# K-Means is run on the set of salient pixels to produce a small, diverse set
# of foreground prompt points that are passed to MobileSAM.
# -----------------------------------------------------------------------------

NUM_CLUSTERS           = 3      # Number of K-Means centroids → SAM prompt points
SALIENCY_THRESHOLD     = 0.1    # Minimum S(x,y) score to treat a pixel as "moving"
MAX_CLUSTERING_SAMPLES = 5000   # Max pixels sampled before K-Means (for speed)

# All SAM prompt points are labelled as foreground (label = 1).
SAM_POINT_LABEL        = 1

# =============================================================================
# SECTION 7: VISUALIZATION & OUTPUT
# =============================================================================

# Segmentation mask overlay colour in BGR (OpenCV convention).
# Default: Neon Green → (B=0, G=255, R=0)
MASK_COLOR = (0, 255, 0)

# Blending transparency for the mask overlay.
# 0.0 = fully transparent, 1.0 = fully opaque.
MASK_ALPHA = 0.5

# Scaling factor applied to each cell in the 2×2 professor dashboard.
# Increase for higher-resolution displays; decrease for faster rendering.
GRID_SIZE = 1.0           # Multiplier (float; e.g., 0.75 for smaller windows)

# Target width (pixels) for each cell in the 2×2 diagnostic grid.
# The height is derived automatically to preserve the source aspect ratio.
GRID_CELL_WIDTH = 640
