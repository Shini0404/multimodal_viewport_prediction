# MUSE-VP Model Components
# Stages 5A–5E of the MUSE-VP pipeline + combined model + loss

from .user_embedding import UserEmbedding
from .dual_lstm import (
    DualStreamLSTM,
    create_head_only_lstm,
    create_eye_only_gaze_lstm,
    create_eye_with_offset_lstm,
    create_full_muse_vp_lstm,
)
from .spatial_attention import EyeGuidedSpatialAttention
from .temporal_attention import TemporalAttention
from .gating_fusion import FaceModulatedGatingFusion
from .muse_vp_model import (
    MUSEVP,
    geodesic_loss,
    create_lstm_only,
    create_star_vp,
    create_plus_eye_lstm,
    create_plus_offset,
    create_plus_eye_spatial,
    create_plus_face,
    create_plus_user,
    create_full_muse_vp,
)

__all__ = [
    # Sub-modules
    "UserEmbedding",
    "DualStreamLSTM",
    "EyeGuidedSpatialAttention",
    "TemporalAttention",
    "FaceModulatedGatingFusion",
    # Combined model
    "MUSEVP",
    "geodesic_loss",
    # LSTM-level factory functions
    "create_head_only_lstm",
    "create_eye_only_gaze_lstm",
    "create_eye_with_offset_lstm",
    "create_full_muse_vp_lstm",
    # Full-model ablation factory functions (rows 1–8)
    "create_lstm_only",
    "create_star_vp",
    "create_plus_eye_lstm",
    "create_plus_offset",
    "create_plus_eye_spatial",
    "create_plus_face",
    "create_plus_user",
    "create_full_muse_vp",
]
