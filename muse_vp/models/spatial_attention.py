"""
=============================================================================
Stage 5B: Eye-Guided Spatial Attention Module
=============================================================================

Performs per-timestep cross-attention between viewport predictions and
saliency features, enriched by the eye gaze direction.  Produces refined
saliency and viewport representations used downstream by the Temporal
Attention module (Stage 5C).

Architecture (from MUSE_VP_FINAL_ARCHITECTURE.md):

    INPUTS
    ──────
    P'          [B, T_H, 3]       LSTM trajectory prediction (Stage 5A)
    S_xyz       [B, T_H, K, 3]    3-D salient point coordinates (SalMap Proc)
    S_weight    [B, T_H, K]       Saliency importance weights
    E_gaze_3d   [B, T_H, 3]       Eye gaze direction (3-D unit vector)  ⭐ NEW

    INPUT PREPARATION
    ─────────────────
    P_{s-in}  = Linear_P(P')                         ∈ R^{T_H × d}
    E_proj    = Linear_E(E_gaze_3d)                   ∈ R^{T_H × d}
    P̂_{s-in} = P_{s-in} + E_proj                     ∈ R^{T_H × d}    ⭐ additive enrichment
    S_input   = Concat(S_xyz, S_weight.unsqueeze(-1)) ∈ R^{T_H × K × 4}
    S_{s-in}  = Linear_S(S_input)                     ∈ R^{T_H × K × d}

    ENCODER — refine saliency with viewpoint + eye context
    ───────────────────────────────────────────────────────
    For each timestep t (batched over B × T_H):
        MHA:  Q = S_{s-in}   [K, d]     saliency queries the viewpoint
              K = P̂_{s-in}  [1, d]     eye-enriched viewpoint as context
              V = P̂_{s-in}  [1, d]
        S_{s-mid} = LayerNorm(MHA_output + S_{s-in})          [K, d]
        S_{s-out} = LayerNorm(FFN(S_{s-mid}) + S_{s-mid})     [K, d]

    DECODER — refine viewpoint with saliency context
    ─────────────────────────────────────────────────
    For each timestep t (batched over B × T_H):
        MHA:  Q = P_{s-in}   [1, d]     viewpoint queries the saliency
              K = S_{s-in}    [K, d]     original saliency as context
              V = S_{s-in}    [K, d]
        P_{s-mid} = LayerNorm(MHA_output + P_{s-in})          [1, d]
        P_{s-out} = LayerNorm(FFN(P_{s-mid}) + P_{s-mid})     [1, d]

    OUTPUTS
    ───────
    S_{s-out}   [B, T_H, K, d_model]   refined saliency features
    P_{s-out}   [B, T_H, d_model]      refined viewpoint features

Cross-attention semantics
─────────────────────────
In both blocks the query determines which sequence gets updated and the
key/value supplies the context:

  • Encoder Q = saliency ⇒ each salient point learns "how relevant am I
    to where the user is looking (head + eyes)?"  Residual on saliency.

  • Decoder Q = viewport ⇒ viewport learns "which salient content is most
    important?"  Residual on viewport.

The eye gaze enrichment (P̂ = P + E_proj) modifies the CONTEXT that the
encoder uses, biasing saliency refinement toward the precise gaze target
without affecting the decoder's residual pathway.

Hyperparameters (defaults from architecture):
    d_model = 64, n_heads = 4, d_ff = 256, K = 32, dropout = 0.1
=============================================================================
"""

import torch
import torch.nn as nn


# ========================================================================= #
#  Building block: Cross-Attention + FFN with post-norm residuals
# ========================================================================= #

class _CrossAttentionBlock(nn.Module):
    """
    A single cross-attention layer followed by a position-wise FFN,
    each with a post-norm residual connection.

        x_mid = LayerNorm(CrossAttn(Q, K, V) + residual)
        x_out = LayerNorm(FFN(x_mid)          + x_mid)

    This matches the architecture doc's encoder/decoder equations.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_attn = nn.LayerNorm(d_model)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query:    [N, L_q, d_model]   sequence being refined
            key:      [N, L_kv, d_model]  context keys
            value:    [N, L_kv, d_model]  context values
            residual: [N, L_q, d_model]   skip-connection source (same shape as query output)

        Returns:
            output:       [N, L_q, d_model]
            attn_weights: [N, L_q, L_kv]   (averaged over heads)
        """
        attn_out, attn_weights = self.cross_attn(query, key, value)
        x = self.norm_attn(attn_out + residual)
        x = self.norm_ffn(self.ffn(x) + x)
        return x, attn_weights


# ========================================================================= #
#  Stage 5B main module
# ========================================================================= #

class EyeGuidedSpatialAttention(nn.Module):
    """
    Eye-Guided Spatial Attention — cross-attention between viewport and
    saliency features, enriched by the user's gaze direction.

    This is the key novel contribution over STAR-VP: the additive eye-gaze
    enrichment biases the saliency refinement toward the precise region the
    user's eyes are fixated on, producing sharper spatial attention than
    head direction alone.

    Args:
        d_model:             Attention model dimension.  Default: 64.
        n_heads:             Number of attention heads.  Must divide d_model.
                             Default: 4  (d_k = 64/4 = 16 per head).
        d_ff:                FFN hidden dimension.  Default: 256  (4× d_model).
        K:                   Number of top-K salient points per frame.
                             Default: 32.
        use_eye_enrichment:  If True, add the projected eye gaze vector to the
                             viewport before using it as encoder context.
                             Set False for STAR-VP baseline (ablation row 2).
                             Default: True.
        dropout:             Dropout rate for attention weights and FFN.
                             Default: 0.1.
    """

    # Fixed input dimensions (from preprocessing / SalMap Processor)
    VIEWPORT_DIM = 3     # P': (x, y, z) predicted head direction
    GAZE_DIM = 3         # E_gaze_3d: (x, y, z) eye gaze direction
    SALIENCY_DIM = 4     # Concat(S_xyz[3], S_weight[1])

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        d_ff: int = 256,
        K: int = 32,
        use_eye_enrichment: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()

        assert d_model % n_heads == 0, (
            f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        )

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.K = K
        self.use_eye_enrichment = use_eye_enrichment

        # =================================================================
        # Input projections
        # =================================================================

        # P' [3] → P_{s-in} [d_model]
        self.proj_viewport = nn.Linear(self.VIEWPORT_DIM, d_model)

        # E_gaze_3d [3] → E_proj [d_model]  (additive enrichment)
        if use_eye_enrichment:
            self.proj_eye = nn.Linear(self.GAZE_DIM, d_model)

        # Concat(S_xyz, S_weight) [4] → S_{s-in} [d_model]
        self.proj_saliency = nn.Linear(self.SALIENCY_DIM, d_model)

        # =================================================================
        # Encoder: refines saliency using eye-enriched viewport as context
        # =================================================================
        self.encoder = _CrossAttentionBlock(d_model, n_heads, d_ff, dropout)

        # =================================================================
        # Decoder: refines viewport using saliency as context
        # =================================================================
        self.decoder = _CrossAttentionBlock(d_model, n_heads, d_ff, dropout)

    # ------------------------------------------------------------------- #
    #  Forward pass
    # ------------------------------------------------------------------- #

    def forward(
        self,
        p_prime: torch.Tensor,
        s_xyz: torch.Tensor,
        s_weight: torch.Tensor,
        e_gaze_3d: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Perform eye-guided spatial cross-attention.

        Args:
            p_prime:    [B, T_H, 3]      LSTM trajectory predictions (from 5A).
            s_xyz:      [B, T_H, K, 3]   3-D saliency coordinates on unit sphere.
            s_weight:   [B, T_H, K]      Saliency importance weights (sum to 1).
            e_gaze_3d:  [B, T_H, 3]      Eye gaze direction (3-D unit vectors).
                        Required when use_eye_enrichment=True.
                        During training: ground-truth future eye gaze.
                        During inference: last observed gaze or extrapolated.

        Returns:
            s_out:  [B, T_H, K, d_model]   Refined saliency features.
            p_out:  [B, T_H, d_model]      Refined viewpoint features.
        """
        B, T_H, K, _ = s_xyz.shape

        # ==================================================================
        # 1. Input preparation
        # ==================================================================

        # Project viewport prediction into d_model space
        # P' [B, T_H, 3] → P_{s-in} [B, T_H, d_model]
        p_s_in = self.proj_viewport(p_prime)

        # Eye-gaze additive enrichment (the novel contribution over STAR-VP)
        # P̂_{s-in} = P_{s-in} + Linear_E(E_gaze_3d)
        # This shifts the viewport representation toward where the eyes are
        # fixated, producing a more precise spatial query for saliency.
        if self.use_eye_enrichment and e_gaze_3d is not None:
            e_proj = self.proj_eye(e_gaze_3d)                  # [B, T_H, d]
            p_hat = p_s_in + e_proj                            # [B, T_H, d]
        else:
            p_hat = p_s_in

        # Project saliency features into d_model space
        # Concat(S_xyz [B,T_H,K,3], S_weight [B,T_H,K,1]) → [B,T_H,K,4]
        s_input = torch.cat(
            [s_xyz, s_weight.unsqueeze(-1)], dim=-1,
        )                                                      # [B, T_H, K, 4]
        s_s_in = self.proj_saliency(s_input)                   # [B, T_H, K, d]

        # ==================================================================
        # 2. Flatten batch × time for efficient per-timestep attention
        # ==================================================================
        # The spatial attention operates independently per timestep, so we
        # merge (B, T_H) into a single batch dimension for the MHA call.
        BT = B * T_H

        # Viewport tokens: [BT, 1, d]  — one viewport token per timestep
        p_hat_flat = p_hat.reshape(BT, 1, self.d_model)
        p_s_in_flat = p_s_in.reshape(BT, 1, self.d_model)

        # Saliency tokens: [BT, K, d]  — K salient points per timestep
        s_s_in_flat = s_s_in.reshape(BT, K, self.d_model)

        # ==================================================================
        # 3. ENCODER — refine saliency using eye-enriched viewport context
        # ==================================================================
        #   Q = S_{s-in}   [BT, K, d]   (saliency is being refined)
        #   K = P̂_{s-in}  [BT, 1, d]   (eye-enriched viewport provides context)
        #   V = P̂_{s-in}  [BT, 1, d]
        #
        # Each of the K saliency tokens "asks" the viewport how relevant it
        # is.  Because K/V has only 1 token, the attention weights are
        # trivially 1.0, but each head's learned projections transform the
        # viewport information differently — the output projection then
        # mixes these head-specific views, effectively broadcasting a rich
        # viewport-derived signal to every saliency token.
        #
        # Residual on S_{s-in}: S_{s-out} = LN(attn + S_{s-in})
        s_out_flat, _ = self.encoder(
            query=s_s_in_flat,       # [BT, K, d]
            key=p_hat_flat,          # [BT, 1, d]
            value=p_hat_flat,        # [BT, 1, d]
            residual=s_s_in_flat,    # [BT, K, d]
        )                            # → [BT, K, d]

        # ==================================================================
        # 4. DECODER — refine viewport using saliency context
        # ==================================================================
        #   Q = P_{s-in}  [BT, 1, d]   (viewport is being refined)
        #   K = S_{s-in}  [BT, K, d]   (original saliency provides context)
        #   V = S_{s-in}  [BT, K, d]
        #
        # The viewport token computes attention weights over K salient
        # points, producing a weighted summary of the video content that
        # is most relevant to the predicted head direction.
        #
        # NOTE: decoder uses the ORIGINAL S_{s-in} as context, not the
        # encoder-refined S_{s-out}.  This parallel design prevents error
        # cascading from encoder to decoder and matches the architecture doc.
        #
        # NOTE: decoder residual uses P_{s-in} (without eye enrichment),
        # not P̂_{s-in}.  Eye gaze only influences the encoder's context,
        # keeping the decoder's residual pathway clean.
        p_out_flat, _ = self.decoder(
            query=p_s_in_flat,       # [BT, 1, d]
            key=s_s_in_flat,         # [BT, K, d]
            value=s_s_in_flat,       # [BT, K, d]
            residual=p_s_in_flat,    # [BT, 1, d]
        )                            # → [BT, 1, d]

        # ==================================================================
        # 5. Reshape back to [B, T_H, ...]
        # ==================================================================
        s_out = s_out_flat.reshape(B, T_H, K, self.d_model)
        p_out = p_out_flat.squeeze(2).reshape(B, T_H, self.d_model)

        return s_out, p_out

    # ------------------------------------------------------------------- #
    #  Helpers
    # ------------------------------------------------------------------- #

    def extra_repr(self) -> str:
        return (
            f"d_model={self.d_model}, n_heads={self.n_heads}, "
            f"d_ff={self.d_ff}, K={self.K}, "
            f"eye_enrichment={'ON' if self.use_eye_enrichment else 'OFF'}"
        )


# ========================================================================= #
#  Self-test
# ========================================================================= #

def _self_test():
    """
    Verify shapes, gradients, and parameter counts for all configurations.
    """
    torch.manual_seed(42)

    B, T_H, K = 4, 25, 32
    d_model, n_heads, d_ff = 64, 4, 256

    # Synthetic inputs (matching preprocessing output ranges)
    p_prime = torch.randn(B, T_H, 3)
    s_xyz = torch.randn(B, T_H, K, 3)
    s_xyz = s_xyz / s_xyz.norm(dim=-1, keepdim=True)  # unit sphere
    s_weight = torch.softmax(torch.randn(B, T_H, K), dim=-1)
    e_gaze = torch.randn(B, T_H, 3)
    e_gaze = e_gaze / e_gaze.norm(dim=-1, keepdim=True)

    configs = {
        "STAR-VP baseline (no eye)": dict(use_eye_enrichment=False),
        "MUSE-VP (with eye gaze)":   dict(use_eye_enrichment=True),
    }

    print(f"{'='*72}")
    print(f"EyeGuidedSpatialAttention self-test")
    print(f"  B={B}, T_H={T_H}, K={K}, d_model={d_model}, "
          f"n_heads={n_heads}, d_ff={d_ff}")
    print(f"{'='*72}")

    all_passed = True

    for name, cfg in configs.items():
        print(f"\n--- {name} ---")
        model = EyeGuidedSpatialAttention(
            d_model=d_model, n_heads=n_heads, d_ff=d_ff, K=K, **cfg,
        )
        print(f"  {model.extra_repr()}")

        n_params = sum(p.numel() for p in model.parameters())
        print(f"  Parameters: {n_params:,}")

        # Forward
        gaze_arg = e_gaze if cfg["use_eye_enrichment"] else None
        s_out, p_out = model(p_prime, s_xyz, s_weight, gaze_arg)

        # Shape checks
        s_ok = tuple(s_out.shape) == (B, T_H, K, d_model)
        p_ok = tuple(p_out.shape) == (B, T_H, d_model)
        print(f"  S_out shape: {tuple(s_out.shape)}  "
              f"{'OK' if s_ok else 'FAIL'}")
        print(f"  P_out shape: {tuple(p_out.shape)}  "
              f"{'OK' if p_ok else 'FAIL'}")
        if not s_ok or not p_ok:
            all_passed = False

        # Gradient flow
        loss = s_out.sum() + p_out.sum()
        loss.backward()
        grad_ok = all(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in model.parameters() if p.requires_grad
        )
        print(f"  Gradient flow: {'OK' if grad_ok else 'FAIL'}")
        if not grad_ok:
            all_passed = False

        model.zero_grad()

        # NaN check
        nan_ok = not (torch.isnan(s_out).any() or torch.isnan(p_out).any())
        print(f"  NaN check:     {'OK' if nan_ok else 'FAIL'}")
        if not nan_ok:
            all_passed = False

        print(f"  S_out range: [{s_out.min():.4f}, {s_out.max():.4f}]")
        print(f"  P_out range: [{p_out.min():.4f}, {p_out.max():.4f}]")

    # --- Test: forward without eye gaze on eye-enabled model ---
    print(f"\n--- Eye-enabled model, no gaze provided (fallback) ---")
    model = EyeGuidedSpatialAttention(
        d_model=d_model, n_heads=n_heads, d_ff=d_ff, K=K,
        use_eye_enrichment=True,
    )
    s_out, p_out = model(p_prime, s_xyz, s_weight, e_gaze_3d=None)
    fallback_ok = (
        tuple(s_out.shape) == (B, T_H, K, d_model)
        and tuple(p_out.shape) == (B, T_H, d_model)
    )
    print(f"  Fallback (no gaze): shapes OK = {fallback_ok}")
    if not fallback_ok:
        all_passed = False

    # --- Test: different T_H values ---
    print(f"\n--- Variable T_H ---")
    model = EyeGuidedSpatialAttention(d_model=d_model, n_heads=n_heads)
    for test_T_H in [1, 5, 50]:
        p_var = torch.randn(2, test_T_H, 3)
        s_xyz_var = torch.randn(2, test_T_H, K, 3)
        s_w_var = torch.softmax(torch.randn(2, test_T_H, K), dim=-1)
        e_var = torch.randn(2, test_T_H, 3)
        s_o, p_o = model(p_var, s_xyz_var, s_w_var, e_var)
        var_ok = (
            tuple(s_o.shape) == (2, test_T_H, K, d_model)
            and tuple(p_o.shape) == (2, test_T_H, d_model)
        )
        print(f"  T_H={test_T_H:>3}: S={tuple(s_o.shape)}, "
              f"P={tuple(p_o.shape)}  {'OK' if var_ok else 'FAIL'}")
        if not var_ok:
            all_passed = False

    print(f"\n{'='*72}")
    print(f"{'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")
    print(f"{'='*72}")
    return all_passed


if __name__ == "__main__":
    _self_test()
