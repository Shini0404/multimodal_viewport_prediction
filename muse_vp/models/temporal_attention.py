"""
=============================================================================
Stage 5C: Temporal Attention Module (ported from STAR-VP, unchanged)
=============================================================================

Transformer encoder-decoder that captures how the relationship between
viewport and saliency evolves ACROSS time.  The spatial module (5B) works
per-frame; this module looks across the full T_H horizon to discover
temporal trends (e.g. "the ball has been moving right since t=1 — by t=5
it'll be far right, and the user will follow").

Architecture (from MUSE_VP_FINAL_ARCHITECTURE.md):

    INPUTS
    ──────
    P'          [B, T_H, 3]              LSTM trajectory prediction (5A)
    S_{s-out}   [B, T_H, K, d_model]     Spatial-refined saliency   (5B)
    P_{s-out}   [B, T_H, d_model]        Spatial-refined viewport   (5B)

    TOKEN CONSTRUCTION  (3 tokens per timestep)
    ──────────────────
    For each timestep t ∈ [0, T_H):
        token_0(t) = Linear_P(P'[t])                       viewport prediction
        token_1(t) = mean_pool(S_{s-out}[t], dim=K)        saliency summary
        token_2(t) = P_{s-out}[t]                          spatial viewport

    ENCODER INPUT  (sequence length = 3 × T_H)
    ─────────────
    C_t = Stack(token_0, token_1, token_2)  +  E_pos  +  E_type
          ─────────────────────────────────    ─────     ──────
          [B, 3·T_H, d_model]                temporal  token-type
                                              position  identity

    The saliency features are aggregated (mean over K) so the temporal
    module focuses on ACROSS-FRAME dynamics — within-frame spatial
    relationships were already captured by the Spatial Attention (5B).

    ENCODER (self-attention)
    ────────────────────────
    Standard Transformer encoder over the 3·T_H token sequence.
    Self-attention discovers which timesteps and token types are related.

    DECODER (cross-attention)
    ────────────────────────
    T_H learned query tokens (one per output timestep) cross-attend to
    the encoder memory.  Produces one d_model vector per future frame.

    OUTPUT HEAD
    ───────────
    P'' = Linear(d_model → 3)            [B, T_H, 3]

    OUTPUTS
    ───────
    P''   [B, T_H, 3]    Content-and-time-aware refined prediction

Hyperparameters (from architecture):
    d_model = 64, n_heads = 4, d_ff = 256, n_enc_layers = 1,
    n_dec_layers = 1, T_H = 25, dropout = 0.1
=============================================================================
"""

import torch
import torch.nn as nn


class TemporalAttention(nn.Module):
    """
    Temporal Attention — Transformer encoder-decoder ported from STAR-VP.

    Encodes temporal dynamics across the prediction horizon by:
    1. Projecting all per-timestep features into a unified token sequence,
    2. Applying self-attention (encoder) to learn cross-timestep patterns,
    3. Decoding with learned queries that cross-attend to the encoded
       sequence to produce refined 3-D predictions.

    Token types per timestep (3 total):
        0 — viewport prediction (projected from P' ∈ R³)
        1 — saliency summary   (mean-pooled from S_{s-out} ∈ R^{K×d})
        2 — spatial viewport   (P_{s-out} ∈ R^d, already d_model)

    Encoder sequence length: 3 × T_H.

    Args:
        d_model:         Token / attention dimension.  Default 64.
        n_heads:         Number of attention heads (must divide d_model).
                         Default 4  (d_k = 16 per head).
        d_ff:            Feed-forward hidden dimension.  Default 256 (4×d_model).
        T_H:             Number of future timesteps to predict.  Default 25.
        n_enc_layers:    Transformer encoder layers.  Default 1.
        n_dec_layers:    Transformer decoder layers.  Default 1.
        dropout:         Dropout for attention weights and FFN.  Default 0.1.
    """

    VIEWPORT_DIM = 3   # P': (x, y, z) predicted head direction
    N_TOKEN_TYPES = 3  # viewport-pred, saliency-summary, spatial-viewport

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        d_ff: int = 256,
        T_H: int = 25,
        n_enc_layers: int = 1,
        n_dec_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()

        assert d_model % n_heads == 0, (
            f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        )

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.T_H = T_H
        self.n_enc_layers = n_enc_layers
        self.n_dec_layers = n_dec_layers

        # =================================================================
        # Input projection: P' [3] → d_model
        # =================================================================
        # S_{s-out} and P_{s-out} are already d_model from spatial attention.
        self.proj_viewport = nn.Linear(self.VIEWPORT_DIM, d_model)

        # =================================================================
        # Learnable positional encoding  (temporal position within horizon)
        # Shared by all 3 token types at the same timestep.
        # =================================================================
        self.pos_encoding = nn.Parameter(torch.empty(T_H, d_model))
        nn.init.trunc_normal_(self.pos_encoding, std=0.02)

        # =================================================================
        # Learnable token-type encoding  (distinguishes the 3 token types)
        # Type 0 = viewport-pred, 1 = saliency-summary, 2 = spatial-viewport
        # =================================================================
        self.type_encoding = nn.Parameter(torch.empty(self.N_TOKEN_TYPES, d_model))
        nn.init.trunc_normal_(self.type_encoding, std=0.02)

        # =================================================================
        # Transformer Encoder  (self-attention over 3×T_H tokens)
        # =================================================================
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=False,          # post-norm (original Transformer)
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=n_enc_layers,
            norm=nn.LayerNorm(d_model),  # final norm after last layer
        )

        # =================================================================
        # Decoder query content  (learned, one per output timestep)
        # Combined with pos_encoding to form the decoder input.
        # =================================================================
        self.dec_query_content = nn.Parameter(torch.empty(T_H, d_model))
        nn.init.trunc_normal_(self.dec_query_content, std=0.02)

        # =================================================================
        # Transformer Decoder  (self-attn on queries + cross-attn to memory)
        # =================================================================
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=False,          # post-norm
        )
        self.decoder = nn.TransformerDecoder(
            dec_layer,
            num_layers=n_dec_layers,
            norm=nn.LayerNorm(d_model),  # final norm
        )

        # =================================================================
        # Output projection: d_model → 3
        # =================================================================
        self.proj_out = nn.Linear(d_model, self.VIEWPORT_DIM)

    # ------------------------------------------------------------------- #
    #  Forward pass
    # ------------------------------------------------------------------- #

    def forward(
        self,
        p_prime: torch.Tensor,
        s_s_out: torch.Tensor,
        p_s_out: torch.Tensor,
    ) -> torch.Tensor:
        """
        Produce temporally refined predictions P''.

        Args:
            p_prime:  [B, T_H, 3]              LSTM trajectory predictions.
            s_s_out:  [B, T_H, K, d_model]     Spatial-refined saliency (5B).
            p_s_out:  [B, T_H, d_model]        Spatial-refined viewport  (5B).

        Returns:
            p_double_prime: [B, T_H, 3]        Content+time aware prediction.
        """
        B, T_H = p_prime.shape[:2]

        # ==================================================================
        # 1. Build per-type token sequences  (each [B, T_H, d_model])
        # ==================================================================

        # Type 0: viewport prediction  P' [B, T_H, 3] → [B, T_H, d]
        vp_tokens = self.proj_viewport(p_prime)

        # Type 1: saliency summary  S_{s-out} [B, T_H, K, d] → [B, T_H, d]
        sal_tokens = s_s_out.mean(dim=2)

        # Type 2: spatial viewport  P_{s-out} already [B, T_H, d]
        sp_tokens = p_s_out

        # ==================================================================
        # 2. Construct encoder sequence  [B, 3·T_H, d_model]
        # ==================================================================
        # Layout: [vp_0..vp_{T-1}, sal_0..sal_{T-1}, sp_0..sp_{T-1}]
        # Grouped by type so the encoding is:
        #   type_encoding[i] repeated T_H times for each group i
        #   pos_encoding[t] repeated 3 times (once per group at position t)
        enc_tokens = torch.cat(
            [vp_tokens, sal_tokens, sp_tokens], dim=1,
        )                                                  # [B, 3·T_H, d]

        # Temporal position: same PE for all 3 token types at the same t.
        # Replicate the T_H-length PE three times (one per type group).
        pos = self.pos_encoding[:T_H]                      # [T_H, d]
        pos_full = pos.repeat(self.N_TOKEN_TYPES, 1)       # [3·T_H, d]

        # Token-type identity: [type0×T_H, type1×T_H, type2×T_H]
        type_full = self.type_encoding.repeat_interleave(
            T_H, dim=0,
        )                                                  # [3·T_H, d]

        enc_input = enc_tokens + pos_full + type_full      # [B, 3·T_H, d]

        # ==================================================================
        # 3. Encoder: self-attention across all temporal tokens
        # ==================================================================
        memory = self.encoder(enc_input)                   # [B, 3·T_H, d]

        # ==================================================================
        # 4. Decoder: learned queries cross-attend to encoder memory
        # ==================================================================
        # Each query corresponds to one future timestep.
        # Content + positional encoding gives both "what to attend to" and
        # "which timestep I represent."
        queries = self.dec_query_content[:T_H] + pos       # [T_H, d]
        queries = queries.unsqueeze(0).expand(B, -1, -1)   # [B, T_H, d]

        dec_out = self.decoder(queries, memory)            # [B, T_H, d]

        # ==================================================================
        # 5. Project to 3-D viewport coordinates
        # ==================================================================
        p_double_prime = self.proj_out(dec_out)            # [B, T_H, 3]

        return p_double_prime

    # ------------------------------------------------------------------- #
    #  Helpers
    # ------------------------------------------------------------------- #

    def extra_repr(self) -> str:
        return (
            f"d_model={self.d_model}, n_heads={self.n_heads}, "
            f"d_ff={self.d_ff}, T_H={self.T_H}, "
            f"enc_layers={self.n_enc_layers}, "
            f"dec_layers={self.n_dec_layers}"
        )


# ========================================================================= #
#  Self-test
# ========================================================================= #

def _self_test():
    """
    Verify shapes, gradients, and parameter counts for the temporal module.
    """
    torch.manual_seed(42)

    B, T_H, K = 4, 25, 32
    d_model, n_heads, d_ff = 64, 4, 256

    # Synthetic inputs
    p_prime = torch.randn(B, T_H, 3)
    s_s_out = torch.randn(B, T_H, K, d_model)
    p_s_out = torch.randn(B, T_H, d_model)

    print(f"{'='*72}")
    print(f"TemporalAttention self-test")
    print(f"  B={B}, T_H={T_H}, K={K}, d_model={d_model}, "
          f"n_heads={n_heads}, d_ff={d_ff}")
    print(f"{'='*72}")

    all_passed = True

    # ------------------------------------------------------------------ #
    # Test 1: standard configuration (1 enc + 1 dec layer)
    # ------------------------------------------------------------------ #
    print(f"\n--- Standard config (1 enc, 1 dec layer) ---")
    model = TemporalAttention(
        d_model=d_model, n_heads=n_heads, d_ff=d_ff, T_H=T_H,
    )
    print(f"  {model.extra_repr()}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,}")

    # --- Expected parameter count ---
    #
    # proj_viewport:     Linear(3→64) = 3×64 + 64 = 256
    # pos_encoding:      [25, 64]                   = 1,600
    # type_encoding:     [3, 64]                     = 192
    # dec_query_content: [25, 64]                   = 1,600
    #
    # Encoder (1 × TransformerEncoderLayer):
    #   self_attn MHA(64,4):
    #     in_proj_weight [192,64] = 12,288
    #     in_proj_bias [192]      = 192
    #     out_proj.weight [64,64] = 4,096
    #     out_proj.bias [64]      = 64         subtotal = 16,640
    #   norm1 LN(64):  128
    #   linear1 [256,64]+[256]: 16,640
    #   linear2 [64,256]+[64]:  16,448
    #   norm2 LN(64):  128
    #   ---> per layer: 49,984
    #   encoder final LN(64):   128
    #   ---> encoder total:     50,112
    #
    # Decoder (1 × TransformerDecoderLayer):
    #   self_attn MHA(64,4):    16,640
    #   norm1 LN(64):           128
    #   multihead_attn MHA(64,4): 16,640
    #   norm2 LN(64):           128
    #   linear1 [256,64]+[256]: 16,640
    #   linear2 [64,256]+[64]:  16,448
    #   norm3 LN(64):           128
    #   ---> per layer: 66,752
    #   decoder final LN(64):   128
    #   ---> decoder total:     66,880
    #
    # proj_out: Linear(64→3) = 64×3 + 3 = 195
    #
    # GRAND TOTAL = 256 + 1600 + 192 + 1600 + 50112 + 66880 + 195
    #             = 120,835
    expected = 120_835
    count_ok = n_params == expected
    print(f"  Expected: {expected:,}  {'OK' if count_ok else 'FAIL'}")
    if not count_ok:
        all_passed = False

    # Forward pass
    p_pp = model(p_prime, s_s_out, p_s_out)

    # Shape check
    shape_ok = tuple(p_pp.shape) == (B, T_H, 3)
    print(f"  Output shape: {tuple(p_pp.shape)}  "
          f"{'OK' if shape_ok else 'FAIL'}")
    if not shape_ok:
        all_passed = False

    # Gradient flow
    loss = p_pp.sum()
    loss.backward()
    grad_ok = all(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.parameters() if p.requires_grad
    )
    print(f"  Gradient flow: {'OK' if grad_ok else 'FAIL'}")
    if not grad_ok:
        all_passed = False
    model.zero_grad()

    # NaN / Inf check
    nan_ok = not (torch.isnan(p_pp).any() or torch.isinf(p_pp).any())
    print(f"  NaN/Inf check: {'OK' if nan_ok else 'FAIL'}")
    if not nan_ok:
        all_passed = False

    print(f"  Output range: [{p_pp.min():.4f}, {p_pp.max():.4f}]")

    # ------------------------------------------------------------------ #
    # Test 2: deeper model (2 enc + 2 dec layers)
    # ------------------------------------------------------------------ #
    print(f"\n--- Deep config (2 enc, 2 dec layers) ---")
    model_deep = TemporalAttention(
        d_model=d_model, n_heads=n_heads, d_ff=d_ff, T_H=T_H,
        n_enc_layers=2, n_dec_layers=2,
    )
    n_deep = sum(p.numel() for p in model_deep.parameters())
    print(f"  Parameters: {n_deep:,}")
    # Extra enc layer = 49,984; extra dec layer = 66,752
    expected_deep = expected + 49_984 + 66_752
    deep_ok = n_deep == expected_deep
    print(f"  Expected: {expected_deep:,}  {'OK' if deep_ok else 'FAIL'}")
    if not deep_ok:
        all_passed = False

    p_pp_deep = model_deep(p_prime, s_s_out, p_s_out)
    deep_shape_ok = tuple(p_pp_deep.shape) == (B, T_H, 3)
    print(f"  Output shape: {tuple(p_pp_deep.shape)}  "
          f"{'OK' if deep_shape_ok else 'FAIL'}")
    if not deep_shape_ok:
        all_passed = False

    # ------------------------------------------------------------------ #
    # Test 3: variable T_H
    # ------------------------------------------------------------------ #
    print(f"\n--- Variable T_H ---")
    for test_T_H in [1, 5, 10]:
        model_var = TemporalAttention(
            d_model=d_model, n_heads=n_heads, d_ff=d_ff, T_H=test_T_H,
        )
        p_var = torch.randn(2, test_T_H, 3)
        s_var = torch.randn(2, test_T_H, K, d_model)
        pv_var = torch.randn(2, test_T_H, d_model)
        out = model_var(p_var, s_var, pv_var)
        var_ok = tuple(out.shape) == (2, test_T_H, 3)
        print(f"  T_H={test_T_H:>3}: {tuple(out.shape)}  "
              f"{'OK' if var_ok else 'FAIL'}")
        if not var_ok:
            all_passed = False

    # ------------------------------------------------------------------ #
    # Test 4: single-sample batch
    # ------------------------------------------------------------------ #
    print(f"\n--- Batch size B=1 ---")
    p1 = torch.randn(1, T_H, 3)
    s1 = torch.randn(1, T_H, K, d_model)
    pv1 = torch.randn(1, T_H, d_model)
    out1 = model(p1, s1, pv1)
    b1_ok = tuple(out1.shape) == (1, T_H, 3)
    print(f"  Output shape: {tuple(out1.shape)}  "
          f"{'OK' if b1_ok else 'FAIL'}")
    if not b1_ok:
        all_passed = False

    # ------------------------------------------------------------------ #
    # Test 5: encoder-only parameter isolation
    # ------------------------------------------------------------------ #
    print(f"\n--- Encoder token isolation ---")
    model2 = TemporalAttention(d_model=d_model, n_heads=n_heads, T_H=T_H)

    # Two inputs that differ only in saliency → outputs should differ
    s_a = torch.randn(2, T_H, K, d_model)
    s_b = torch.randn(2, T_H, K, d_model)
    with torch.no_grad():
        out_a = model2(p_prime[:2], s_a, p_s_out[:2])
        out_b = model2(p_prime[:2], s_b, p_s_out[:2])
    diff = (out_a - out_b).abs().sum().item()
    iso_ok = diff > 1e-6
    print(f"  Different saliency → different output: "
          f"diff={diff:.4f}  {'OK' if iso_ok else 'FAIL'}")
    if not iso_ok:
        all_passed = False

    print(f"\n{'='*72}")
    print(f"{'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")
    print(f"{'='*72}")
    return all_passed


if __name__ == "__main__":
    _self_test()
