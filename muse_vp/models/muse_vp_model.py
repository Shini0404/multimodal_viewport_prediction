"""
=============================================================================
MUSE-VP: Multi-Modal User-Specific Enhanced Viewport Prediction
=============================================================================

The complete Stage 5 model that wires together all five sub-modules into a
single end-to-end nn.Module:

    5E  UserEmbedding             (inside DualStreamLSTM)
    5A  DualStreamLSTM            → P' [B, T_H, 3]
    5B  EyeGuidedSpatialAttention → S_{s-out}, P_{s-out}
    5C  TemporalAttention         → P'' [B, T_H, 3]
    5D  FaceModulatedGatingFusion → P̂  [B, T_H, 3]  (unit vectors)

Data flow (full MUSE-VP, ablation row 8):

    PAST INPUTS                     FUTURE / SALIENCY INPUTS
    ───────────                     ────────────────────────
    head_3d  [B,T_M,3]             s_xyz    [B,T_H,K,3]
    eye_3d   [B,T_M,3]             s_weight [B,T_H,K]
    offset   [B,T_M,3]             e_gaze_3d[B,T_H,3]
    fixation [B,T_M,2]             face_raw [B,5]
    user_id  [B]
         │                                │
         ▼                                │
    ┌──────────┐                          │
    │ 5A LSTM  │─── P' ──┬───────────────┼──────────────────────┐
    └──────────┘         │               │                      │
                         ▼               ▼                      │
                   ┌───────────────────────────┐                │
                   │ 5B Spatial Attention       │                │
                   │   inputs: P', S, e_gaze   │                │
                   └──┬────────────┬───────────┘                │
                      │            │                            │
                 S_{s-out}    P_{s-out}                         │
                      │            │                            │
                      ▼            ▼                            │
                   ┌──────────────────────┐                     │
                   │ 5C Temporal Attention │                     │
                   │  inputs: P', S, P    │                     │
                   └──────────┬───────────┘                     │
                              │                                 │
                            P''                                 │
                              │                                 │
                              ▼                                 ▼
                   ┌─────────────────────────────────────────────┐
                   │ 5D Gating Fusion                            │
                   │  inputs: P', P'', face_raw                  │
                   └──────────────────┬──────────────────────────┘
                                      │
                                      ▼
                                   P̂ [B, T_H, 3]   (unit vectors)

Ablation table  (each row ADDS one component over the previous):

    Row  Name                  Adds
    ───  ────────────────────  ──────────────────────────────────
     0   Linear Extrapolation  (not a neural model, external)
     1   LSTM-only             Head-only LSTM
     2   STAR-VP (reproduced)  + Spatial + Temporal + Gating
     3   + Eye in LSTM         + eye_3d stream in LSTM
     4   + Eye-Head Offset     + offset features in eye LSTM
     5   + Eye Spatial         + eye enrichment in spatial attn
     6   + Face Gating         + face features in gating
     7   + User Embedding      + user personalization
     8   MUSE-VP (full)        + fixation features → everything ON
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dual_lstm import DualStreamLSTM
from .spatial_attention import EyeGuidedSpatialAttention
from .temporal_attention import TemporalAttention
from .gating_fusion import FaceModulatedGatingFusion


class MUSEVP(nn.Module):
    """
    Full MUSE-VP model — combines DualStreamLSTM, EyeGuidedSpatialAttention,
    TemporalAttention, and FaceModulatedGatingFusion into a single forward
    pass that maps raw tracking features to predicted future head positions.

    The ``use_content_pipeline`` flag controls whether the spatial→temporal→
    gating chain is active.  When False (ablation row 1), only the LSTM
    prediction is used (with L2 normalization to the unit sphere).

    Args:
        T_M:                 Past observation window (frames).  Default 25.
        T_H:                 Future prediction horizon (frames).  Default 25.
        hidden_dim:          LSTM hidden dimension.  Default 128.
        num_lstm_layers:     LSTM layer count.  Default 1.
        num_users:           Users in the embedding table.  Default 24.
        user_embedding_dim:  User personality vector size.  Default 32.
        use_eye_stream:      Enable eye LSTM stream (row 3+).
        use_offset:          Include offset in eye stream (row 4+).
        use_fixation:        Include fixation in eye stream (row 8).
        use_user_embedding:  Enable user embedding for LSTM init (row 7+).
        d_model:             Attention model dim.  Default 64.
        n_heads:             Attention heads.  Default 4.
        d_ff:                Attention FFN dim.  Default 256.
        K:                   Top-K saliency points.  Default 32.
        use_eye_enrichment:  Eye gaze in spatial attention (row 5+).
        n_enc_layers:        Temporal encoder layers.  Default 1.
        n_dec_layers:        Temporal decoder layers.  Default 1.
        face_raw_dim:        Raw face feature dim.  Default 5.
        d_f:                 Face embedding dim.  Default 16.
        gating_hidden:       Gating MLP hidden dim.  Default 128.
        use_face:            Face features in gating (row 6+).
        use_content_pipeline: Enable spatial→temporal→gating (row 2+).
        dropout:             Dropout for attention modules.  Default 0.1.
    """

    def __init__(
        self,
        # Window sizes
        T_M: int = 25,
        T_H: int = 25,
        # LSTM (5A) config
        hidden_dim: int = 128,
        num_lstm_layers: int = 1,
        num_users: int = 24,
        user_embedding_dim: int = 32,
        use_eye_stream: bool = True,
        use_offset: bool = True,
        use_fixation: bool = True,
        use_user_embedding: bool = True,
        # Attention config (shared 5B/5C)
        d_model: int = 64,
        n_heads: int = 4,
        d_ff: int = 256,
        K: int = 32,
        # Spatial attention (5B)
        use_eye_enrichment: bool = True,
        # Temporal attention (5C)
        n_enc_layers: int = 1,
        n_dec_layers: int = 1,
        # Gating fusion (5D)
        face_raw_dim: int = 5,
        d_f: int = 16,
        gating_hidden: int = 128,
        use_face: bool = True,
        # Pipeline switches
        use_content_pipeline: bool = True,
        # General
        dropout: float = 0.1,
    ):
        super().__init__()

        self.T_M = T_M
        self.T_H = T_H
        self.use_content_pipeline = use_content_pipeline

        # =================================================================
        # 5A: Dual-Stream LSTM  (always present)
        #     Includes 5E UserEmbedding when use_user_embedding=True
        # =================================================================
        self.lstm = DualStreamLSTM(
            T_H=T_H,
            hidden_dim=hidden_dim,
            num_lstm_layers=num_lstm_layers,
            num_users=num_users,
            user_embedding_dim=user_embedding_dim,
            use_eye_stream=use_eye_stream,
            use_offset=use_offset,
            use_fixation=use_fixation,
            use_user_embedding=use_user_embedding,
        )

        if use_content_pipeline:
            # =============================================================
            # 5B: Eye-Guided Spatial Attention
            # =============================================================
            self.spatial_attn = EyeGuidedSpatialAttention(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                K=K,
                use_eye_enrichment=use_eye_enrichment,
                dropout=dropout,
            )

            # =============================================================
            # 5C: Temporal Attention
            # =============================================================
            self.temporal_attn = TemporalAttention(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                T_H=T_H,
                n_enc_layers=n_enc_layers,
                n_dec_layers=n_dec_layers,
                dropout=dropout,
            )

            # =============================================================
            # 5D: Face-Modulated Gating Fusion
            # =============================================================
            self.gating = FaceModulatedGatingFusion(
                T_H=T_H,
                face_raw_dim=face_raw_dim,
                d_f=d_f,
                gating_hidden=gating_hidden,
                use_face=use_face,
            )

    # ------------------------------------------------------------------- #
    #  Forward pass
    # ------------------------------------------------------------------- #

    def forward(
        self,
        head_3d: torch.Tensor,
        eye_3d: torch.Tensor | None = None,
        offset: torch.Tensor | None = None,
        fixation: torch.Tensor | None = None,
        s_xyz: torch.Tensor | None = None,
        s_weight: torch.Tensor | None = None,
        e_gaze_3d: torch.Tensor | None = None,
        face_raw: torch.Tensor | None = None,
        user_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Full MUSE-VP forward pass.

        Args:
            head_3d:    [B, T_M, 3]      Past head direction (unit vectors).
                        Required for all configurations.
            eye_3d:     [B, T_M, 3]      Past eye gaze direction.
                        Required when use_eye_stream=True.
            offset:     [B, T_M, 3]      Normalized eye-head offset.
                        Required when use_offset=True.
            fixation:   [B, T_M, 2]      Fixation features.
                        Required when use_fixation=True.
            s_xyz:      [B, T_H, K, 3]   Future saliency 3-D coordinates.
                        Required when use_content_pipeline=True.
            s_weight:   [B, T_H, K]      Future saliency weights.
                        Required when use_content_pipeline=True.
            e_gaze_3d:  [B, T_H, 3]      Future eye gaze direction.
                        Used when use_eye_enrichment=True.
                        Training: ground-truth future gaze.
                        Inference: last observed gaze or extrapolated.
            face_raw:   [B, 5]           Face expression features.
                        Used when use_face=True.
            user_id:    [B]              Integer user IDs in [0, num_users).
                        Used when use_user_embedding=True.

        Returns:
            p_hat: [B, T_H, 3]  Predicted future head positions (unit vectors).
        """
        # ==================================================================
        # Stage 5A: Dual-Stream LSTM → P'
        # ==================================================================
        p_prime = self.lstm(head_3d, eye_3d, offset, fixation, user_id)

        # ------------------------------------------------------------------
        # LSTM-only mode (ablation row 1): no content pipeline
        # ------------------------------------------------------------------
        if not self.use_content_pipeline:
            return F.normalize(p_prime, p=2, dim=-1)

        # ==================================================================
        # Stage 5B: Eye-Guided Spatial Attention → S_{s-out}, P_{s-out}
        # ==================================================================
        s_s_out, p_s_out = self.spatial_attn(
            p_prime, s_xyz, s_weight, e_gaze_3d,
        )

        # ==================================================================
        # Stage 5C: Temporal Attention → P''
        # ==================================================================
        p_double_prime = self.temporal_attn(p_prime, s_s_out, p_s_out)

        # ==================================================================
        # Stage 5D: Face-Modulated Gating Fusion → P̂
        # ==================================================================
        p_hat = self.gating(p_prime, p_double_prime, face_raw)

        return p_hat

    def forward_with_intermediates(
        self,
        head_3d: torch.Tensor,
        eye_3d: torch.Tensor | None = None,
        offset: torch.Tensor | None = None,
        fixation: torch.Tensor | None = None,
        s_xyz: torch.Tensor | None = None,
        s_weight: torch.Tensor | None = None,
        e_gaze_3d: torch.Tensor | None = None,
        face_raw: torch.Tensor | None = None,
        user_id: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Same as forward() but also returns intermediate activations
        for analysis, visualization, and per-stage ablation evaluation.

        Returns:
            p_hat:          [B, T_H, 3]  Final prediction.
            intermediates:  dict with keys:
                'p_prime'         [B, T_H, 3]              LSTM prediction
                'p_double_prime'  [B, T_H, 3]              Temporal prediction
                's_s_out'         [B, T_H, K, d_model]     Refined saliency
                'p_s_out'         [B, T_H, d_model]        Refined viewport
        """
        p_prime = self.lstm(head_3d, eye_3d, offset, fixation, user_id)

        intermediates = {"p_prime": p_prime}

        if not self.use_content_pipeline:
            p_hat = F.normalize(p_prime, p=2, dim=-1)
            return p_hat, intermediates

        s_s_out, p_s_out = self.spatial_attn(
            p_prime, s_xyz, s_weight, e_gaze_3d,
        )
        intermediates["s_s_out"] = s_s_out
        intermediates["p_s_out"] = p_s_out

        p_double_prime = self.temporal_attn(p_prime, s_s_out, p_s_out)
        intermediates["p_double_prime"] = p_double_prime

        p_hat = self.gating(p_prime, p_double_prime, face_raw)

        return p_hat, intermediates

    # ------------------------------------------------------------------- #
    #  Helpers
    # ------------------------------------------------------------------- #

    def extra_repr(self) -> str:
        return (
            f"T_M={self.T_M}, T_H={self.T_H}, "
            f"content_pipeline={'ON' if self.use_content_pipeline else 'OFF'}"
        )


# ========================================================================= #
#  Geodesic loss  (Stage 6)
# ========================================================================= #

def geodesic_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """
    Mean geodesic (angular) distance on the unit sphere.

    This is the standard loss for viewport prediction (same as STAR-VP).
    It measures the arc-length between predicted and actual head positions,
    which is geometrically correct for spherical data.

    Formula:
        L = (1 / (B × T_H)) × Σ arccos( clamp( ⟨P̂, P_gt⟩ ) )

    Args:
        pred:   [B, T_H, 3]  Predicted head positions (unit vectors).
        target: [B, T_H, 3]  Ground-truth head positions (unit vectors).

    Returns:
        Scalar loss — mean angular distance in radians.
        Multiply by (180/π) to convert to degrees.
    """
    cos_sim = (pred * target).sum(dim=-1)                  # [B, T_H]
    cos_sim = cos_sim.clamp(-1.0 + 1e-7, 1.0 - 1e-7)     # numerical safety
    return torch.acos(cos_sim).mean()


# ========================================================================= #
#  Ablation presets — one factory function per row of the ablation table
# ========================================================================= #

def create_lstm_only(**kwargs) -> MUSEVP:
    """Row 1: LSTM-only (head, no attention, no gating)."""
    return MUSEVP(
        use_eye_stream=False,
        use_offset=False,
        use_fixation=False,
        use_user_embedding=False,
        use_content_pipeline=False,
        **kwargs,
    )


def create_star_vp(**kwargs) -> MUSEVP:
    """Row 2: STAR-VP reproduced (head LSTM + spatial + temporal + gating)."""
    return MUSEVP(
        use_eye_stream=False,
        use_offset=False,
        use_fixation=False,
        use_user_embedding=False,
        use_eye_enrichment=False,
        use_face=False,
        use_content_pipeline=True,
        **kwargs,
    )


def create_plus_eye_lstm(**kwargs) -> MUSEVP:
    """Row 3: + Eye in LSTM (eye_3d stream, no offset/fixation)."""
    return MUSEVP(
        use_eye_stream=True,
        use_offset=False,
        use_fixation=False,
        use_user_embedding=False,
        use_eye_enrichment=False,
        use_face=False,
        use_content_pipeline=True,
        **kwargs,
    )


def create_plus_offset(**kwargs) -> MUSEVP:
    """Row 4: + Eye-Head Offset (eye_3d + offset in LSTM)."""
    return MUSEVP(
        use_eye_stream=True,
        use_offset=True,
        use_fixation=False,
        use_user_embedding=False,
        use_eye_enrichment=False,
        use_face=False,
        use_content_pipeline=True,
        **kwargs,
    )


def create_plus_eye_spatial(**kwargs) -> MUSEVP:
    """Row 5: + Eye Spatial (add eye gaze enrichment to spatial attention)."""
    return MUSEVP(
        use_eye_stream=True,
        use_offset=True,
        use_fixation=False,
        use_user_embedding=False,
        use_eye_enrichment=True,
        use_face=False,
        use_content_pipeline=True,
        **kwargs,
    )


def create_plus_face(**kwargs) -> MUSEVP:
    """Row 6: + Face Gating (add face features to gating fusion)."""
    return MUSEVP(
        use_eye_stream=True,
        use_offset=True,
        use_fixation=False,
        use_user_embedding=False,
        use_eye_enrichment=True,
        use_face=True,
        use_content_pipeline=True,
        **kwargs,
    )


def create_plus_user(**kwargs) -> MUSEVP:
    """Row 7: + User Embedding (add user personalization)."""
    return MUSEVP(
        use_eye_stream=True,
        use_offset=True,
        use_fixation=False,
        use_user_embedding=True,
        use_eye_enrichment=True,
        use_face=True,
        use_content_pipeline=True,
        **kwargs,
    )


def create_full_muse_vp(**kwargs) -> MUSEVP:
    """Row 8: Full MUSE-VP (everything enabled)."""
    return MUSEVP(
        use_eye_stream=True,
        use_offset=True,
        use_fixation=True,
        use_user_embedding=True,
        use_eye_enrichment=True,
        use_face=True,
        use_content_pipeline=True,
        **kwargs,
    )


# ========================================================================= #
#  Self-test
# ========================================================================= #

def _self_test():
    """
    End-to-end verification of MUSEVP for every ablation configuration.
    Checks shapes, unit-vector output, gradient flow, loss computation,
    intermediate outputs, and parameter composition.
    """
    torch.manual_seed(42)

    B, T_M, T_H, K = 4, 25, 25, 32
    d_model = 64
    NUM_USERS = 8

    # --- Synthetic inputs ---
    head_3d = F.normalize(torch.randn(B, T_M, 3), dim=-1)
    eye_3d  = F.normalize(torch.randn(B, T_M, 3), dim=-1)
    offset  = torch.randn(B, T_M, 3) * 0.3
    fixation = torch.cat([
        (torch.rand(B, T_M, 1) > 0.5).float(),
        torch.rand(B, T_M, 1),
    ], dim=-1)

    s_xyz = F.normalize(torch.randn(B, T_H, K, 3), dim=-1)
    s_weight = torch.softmax(torch.randn(B, T_H, K), dim=-1)
    e_gaze = F.normalize(torch.randn(B, T_H, 3), dim=-1)
    face_raw = torch.rand(B, 5)
    user_id = torch.randint(0, NUM_USERS, (B,))
    target = F.normalize(torch.randn(B, T_H, 3), dim=-1)

    ablation_rows = {
        "Row 1  LSTM-only":       create_lstm_only,
        "Row 2  STAR-VP":         create_star_vp,
        "Row 3  +Eye LSTM":       create_plus_eye_lstm,
        "Row 4  +Offset":         create_plus_offset,
        "Row 5  +Eye Spatial":    create_plus_eye_spatial,
        "Row 6  +Face":           create_plus_face,
        "Row 7  +User":           create_plus_user,
        "Row 8  Full MUSE-VP":    create_full_muse_vp,
    }

    print(f"{'='*72}")
    print(f"MUSEVP end-to-end self-test")
    print(f"  B={B}, T_M={T_M}, T_H={T_H}, K={K}, d_model={d_model}")
    print(f"{'='*72}")

    all_passed = True

    for name, factory in ablation_rows.items():
        print(f"\n--- {name} ---")

        model = factory(
            T_M=T_M, T_H=T_H, K=K, d_model=d_model,
            num_users=NUM_USERS,
        )

        n_params = sum(p.numel() for p in model.parameters())
        print(f"  Parameters: {n_params:,}")

        # Forward
        p_hat = model(
            head_3d, eye_3d, offset, fixation,
            s_xyz, s_weight, e_gaze, face_raw, user_id,
        )

        # Shape check
        shape_ok = tuple(p_hat.shape) == (B, T_H, 3)
        print(f"  Shape: {tuple(p_hat.shape)}  "
              f"{'OK' if shape_ok else 'FAIL'}")
        if not shape_ok:
            all_passed = False

        # Unit vector check
        norms = p_hat.norm(dim=-1)
        unit_ok = torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
        print(f"  Unit vectors: [{norms.min():.6f}, {norms.max():.6f}]  "
              f"{'OK' if unit_ok else 'FAIL'}")
        if not unit_ok:
            all_passed = False

        # NaN / Inf
        nan_ok = not (torch.isnan(p_hat).any() or torch.isinf(p_hat).any())
        if not nan_ok:
            print(f"  NaN/Inf: FAIL")
            all_passed = False

        # Loss computation
        loss = geodesic_loss(p_hat, target)
        loss_ok = loss.isfinite().item() and loss.item() >= 0
        print(f"  Geodesic loss: {loss.item():.4f} rad "
              f"({loss.item() * 180 / 3.14159:.2f}°)  "
              f"{'OK' if loss_ok else 'FAIL'}")
        if not loss_ok:
            all_passed = False

        # Gradient flow
        loss.backward()
        grad_ok = all(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in model.parameters() if p.requires_grad
        )
        print(f"  Gradient flow: {'OK' if grad_ok else 'FAIL'}")
        if not grad_ok:
            all_passed = False
        model.zero_grad()

    # ------------------------------------------------------------------ #
    # Test: forward_with_intermediates
    # ------------------------------------------------------------------ #
    print(f"\n--- forward_with_intermediates (full model) ---")
    model = create_full_muse_vp(
        T_M=T_M, T_H=T_H, K=K, d_model=d_model, num_users=NUM_USERS,
    )
    p_hat, inter = model.forward_with_intermediates(
        head_3d, eye_3d, offset, fixation,
        s_xyz, s_weight, e_gaze, face_raw, user_id,
    )

    expected_keys = {"p_prime", "p_double_prime", "s_s_out", "p_s_out"}
    keys_ok = set(inter.keys()) == expected_keys
    print(f"  Keys: {sorted(inter.keys())}  "
          f"{'OK' if keys_ok else 'FAIL'}")
    if not keys_ok:
        all_passed = False

    shapes_ok = (
        tuple(inter["p_prime"].shape) == (B, T_H, 3)
        and tuple(inter["p_double_prime"].shape) == (B, T_H, 3)
        and tuple(inter["s_s_out"].shape) == (B, T_H, K, d_model)
        and tuple(inter["p_s_out"].shape) == (B, T_H, d_model)
    )
    print(f"  Intermediate shapes: {'OK' if shapes_ok else 'FAIL'}")
    if not shapes_ok:
        all_passed = False

    # ------------------------------------------------------------------ #
    # Test: forward_with_intermediates (LSTM-only, fewer keys)
    # ------------------------------------------------------------------ #
    print(f"\n--- forward_with_intermediates (LSTM-only) ---")
    model_lstm = create_lstm_only(T_M=T_M, T_H=T_H)
    p_hat_l, inter_l = model_lstm.forward_with_intermediates(head_3d)
    lstm_keys_ok = set(inter_l.keys()) == {"p_prime"}
    print(f"  Keys: {sorted(inter_l.keys())}  "
          f"{'OK' if lstm_keys_ok else 'FAIL'}")
    if not lstm_keys_ok:
        all_passed = False

    # ------------------------------------------------------------------ #
    # Test: parameter composition (full model = sum of sub-modules)
    # ------------------------------------------------------------------ #
    print(f"\n--- Parameter composition (full model) ---")
    model = create_full_muse_vp(
        T_M=T_M, T_H=T_H, K=K, d_model=d_model, num_users=NUM_USERS,
    )
    total = sum(p.numel() for p in model.parameters())
    lstm_p = sum(p.numel() for p in model.lstm.parameters())
    spatial_p = sum(p.numel() for p in model.spatial_attn.parameters())
    temporal_p = sum(p.numel() for p in model.temporal_attn.parameters())
    gating_p = sum(p.numel() for p in model.gating.parameters())
    composed = lstm_p + spatial_p + temporal_p + gating_p
    comp_ok = total == composed
    print(f"  Total:    {total:,}")
    print(f"  LSTM:     {lstm_p:,}")
    print(f"  Spatial:  {spatial_p:,}")
    print(f"  Temporal: {temporal_p:,}")
    print(f"  Gating:   {gating_p:,}")
    print(f"  Sum:      {composed:,}  "
          f"{'OK' if comp_ok else 'FAIL'}")
    if not comp_ok:
        all_passed = False

    # ------------------------------------------------------------------ #
    # Test: geodesic loss properties
    # ------------------------------------------------------------------ #
    print(f"\n--- Geodesic loss properties ---")

    # Identical vectors → near-zero loss
    # (not exactly zero because arccos(clamp(1.0, max=1-ε)) ≈ sqrt(2ε))
    v = F.normalize(torch.randn(2, T_H, 3), dim=-1)
    zero_loss = geodesic_loss(v, v).item()
    zero_ok = zero_loss < 1e-3
    print(f"  Identical inputs: loss={zero_loss:.8f}  "
          f"{'OK' if zero_ok else 'FAIL'}")
    if not zero_ok:
        all_passed = False

    # Opposite vectors → loss ≈ π
    v_opp = -v
    pi_loss = geodesic_loss(v, v_opp).item()
    pi_ok = abs(pi_loss - 3.14159) < 0.01
    print(f"  Opposite inputs: loss={pi_loss:.4f} (π={3.14159:.4f})  "
          f"{'OK' if pi_ok else 'FAIL'}")
    if not pi_ok:
        all_passed = False

    # Loss is non-negative
    rand_loss = geodesic_loss(
        F.normalize(torch.randn(10, T_H, 3), dim=-1),
        F.normalize(torch.randn(10, T_H, 3), dim=-1),
    ).item()
    pos_ok = rand_loss >= 0
    print(f"  Non-negative: loss={rand_loss:.4f}  "
          f"{'OK' if pos_ok else 'FAIL'}")
    if not pos_ok:
        all_passed = False

    # Gradient flows through loss
    pred_leaf = torch.randn(2, T_H, 3, requires_grad=True)
    pred_g = F.normalize(pred_leaf, dim=-1)
    tgt_g = F.normalize(torch.randn(2, T_H, 3), dim=-1)
    gl = geodesic_loss(pred_g, tgt_g)
    gl.backward()
    grad_loss_ok = pred_leaf.grad is not None and pred_leaf.grad.abs().sum() > 0
    print(f"  Loss gradient flow: {'OK' if grad_loss_ok else 'FAIL'}")
    if not grad_loss_ok:
        all_passed = False

    # ------------------------------------------------------------------ #
    # Test: monotonic parameter growth across ablation rows
    # ------------------------------------------------------------------ #
    print(f"\n--- Ablation parameter growth ---")
    prev_params = 0
    for name, factory in ablation_rows.items():
        m = factory(T_M=T_M, T_H=T_H, K=K, d_model=d_model,
                     num_users=NUM_USERS)
        p = sum(pp.numel() for pp in m.parameters())
        growth = "  +" if p > prev_params else ("  =" if p == prev_params else "  ↓")
        print(f"  {name}: {p:>10,}{growth}")
        if p < prev_params:
            print(f"    WARNING: params decreased — check ablation ordering")
        prev_params = p

    print(f"\n{'='*72}")
    print(f"{'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")
    print(f"{'='*72}")
    return all_passed


if __name__ == "__main__":
    _self_test()
