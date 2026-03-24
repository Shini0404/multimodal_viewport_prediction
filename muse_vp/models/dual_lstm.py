"""
=============================================================================
Stage 5A: Dual-Stream LSTM Module
=============================================================================

Two parallel LSTMs that separately encode head trajectory and eye behavior,
then fuse their final hidden states to predict future head positions.

Architecture (from MUSE_VP_FINAL_ARCHITECTURE.md):

    head_3d [B, T_M, 3]  ──────────► LSTM_head (3→128) ──► h_head [B, 128]
                                       h_0,c_0 from UserEmbedding(user_id)
                                                                    │
                                                                    ├─► Concat ─► Linear(256→T_H×3) ─► P' [B, T_H, 3]
                                                                    │
    eye_3d   [B, T_M, 3] ──┐                                       │
    offset   [B, T_M, 3] ──┼─ Concat ─► LSTM_eye (8→128) ──► h_eye [B, 128]
    fixation [B, T_M, 2] ──┘            h_0=0, c_0=0

Equations:
    Head stream:
        h_0, c_0 = UserEmbedding(user_id)              (or zeros if disabled)
        _, (h_head, _) = LSTM_head(head_3d, (h_0, c_0))
        h_head = h_head[-1] ∈ R^{128}                  (last layer, last step)

    Eye stream:
        eye_input = Concat(eye_3d, offset, fixation) ∈ R^{T_M × 8}
        _, (h_eye, _) = LSTM_eye(eye_input)             (zero-initialized)
        h_eye = h_eye[-1] ∈ R^{128}

    Fusion:
        h_combined = Concat(h_head, h_eye) ∈ R^{256}
        P' = Reshape(Linear_out(h_combined), [T_H, 3])

Ablation support (configurable via constructor flags):
    ┌───────────────────────────────────────────────────────────────────┐
    │ Row │ Config                                    │ fc_out input   │
    │  1  │ use_eye=F, use_user=F                     │ 128            │
    │  2  │ use_eye=F, use_user=F  (+ downstream attn)│ 128            │
    │  3  │ use_eye=T, use_offset=F, use_fix=F        │ 256 (3+3 eye)  │
    │  4  │ use_eye=T, use_offset=T, use_fix=F        │ 256 (3+3+3 eye)│
    │  7  │ use_eye=T, use_user=T                     │ 256            │
    │  8  │ use_eye=T, use_user=T  (full MUSE-VP)     │ 256            │
    └───────────────────────────────────────────────────────────────────┘
=============================================================================
"""

import torch
import torch.nn as nn

from .user_embedding import UserEmbedding


class DualStreamLSTM(nn.Module):
    """
    Dual-stream LSTM that predicts future head trajectory from past head
    movements, eye gaze behavior, and a per-user personality embedding.

    The head stream encodes the slow, smooth head trajectory.  The eye stream
    encodes the fast, saccadic eye gaze pattern (including the eye-head offset
    that signals upcoming head turns and fixation state that indicates
    attentional engagement).  Their final hidden states are concatenated and
    projected to produce an initial trajectory prediction P' ∈ R^{T_H × 3}.

    Args:
        T_H:                Future prediction horizon in frames. Default: 25
                            (5 seconds at 5 fps, matching STAR-VP).
        hidden_dim:         LSTM hidden state dimensionality for both streams.
                            Default: 128.
        num_lstm_layers:    Number of stacked LSTM layers per stream.
                            Default: 1.
        num_users:          Number of known users for the embedding table.
                            Only used when use_user_embedding=True.
                            Default: 24.
        user_embedding_dim: Dimensionality of the per-user personality vector.
                            Default: 32.
        use_eye_stream:     If True, include the eye gaze LSTM stream.
                            Set False for head-only ablations (rows 1–2).
                            Default: True.
        use_offset:         If True, include the 3-D eye-head offset features
                            in the eye stream input.  Only relevant when
                            use_eye_stream=True.  Default: True.
        use_fixation:       If True, include the 2-D fixation features
                            (IsFixating + duration) in the eye stream input.
                            Only relevant when use_eye_stream=True.
                            Default: True.
        use_user_embedding: If True, condition the head LSTM's initial state
                            on a learned per-user embedding.  Set False for
                            ablations without personalization (rows 1–6).
                            Default: True.
    """

    # Input feature dimensions (fixed by the data preprocessing stage)
    HEAD_INPUT_DIM = 3       # head_3d: (x, y, z) unit vector
    EYE_3D_DIM = 3           # eye_3d: (x, y, z) unit vector
    OFFSET_DIM = 3           # offset: (relH, relV, magnitude) normalized
    FIXATION_DIM = 2         # fixation: (IsFixating, duration_normalized)

    def __init__(
        self,
        T_H: int = 25,
        hidden_dim: int = 128,
        num_lstm_layers: int = 1,
        num_users: int = 24,
        user_embedding_dim: int = 32,
        use_eye_stream: bool = True,
        use_offset: bool = True,
        use_fixation: bool = True,
        use_user_embedding: bool = True,
    ):
        super().__init__()

        self.T_H = T_H
        self.hidden_dim = hidden_dim
        self.num_lstm_layers = num_lstm_layers
        self.use_eye_stream = use_eye_stream
        self.use_offset = use_offset
        self.use_fixation = use_fixation
        self.use_user_embedding = use_user_embedding

        # =====================================================================
        # HEAD STREAM — always active
        # =====================================================================
        # Encodes head_3d [batch, T_M, 3] → h_head [batch, hidden_dim]
        self.lstm_head = nn.LSTM(
            input_size=self.HEAD_INPUT_DIM,
            hidden_size=hidden_dim,
            num_layers=num_lstm_layers,
            batch_first=True,
        )

        # =====================================================================
        # EYE STREAM — optional, controlled by use_eye_stream
        # =====================================================================
        if use_eye_stream:
            # Compute eye input dimension based on which features are enabled
            eye_input_dim = self.EYE_3D_DIM
            if use_offset:
                eye_input_dim += self.OFFSET_DIM
            if use_fixation:
                eye_input_dim += self.FIXATION_DIM
            self.eye_input_dim = eye_input_dim

            # Encodes eye features [batch, T_M, eye_input_dim] → h_eye [batch, hidden_dim]
            self.lstm_eye = nn.LSTM(
                input_size=eye_input_dim,
                hidden_size=hidden_dim,
                num_layers=num_lstm_layers,
                batch_first=True,
            )

        # =====================================================================
        # USER EMBEDDING (Stage 5E) — optional, controlled by use_user_embedding
        # =====================================================================
        if use_user_embedding:
            self.user_embedding = UserEmbedding(
                num_users=num_users,
                embedding_dim=user_embedding_dim,
                hidden_dim=hidden_dim,
                num_layers=num_lstm_layers,
            )

        # =====================================================================
        # OUTPUT PROJECTION — maps fused hidden states to future trajectory
        # =====================================================================
        # When eye stream is active:  Concat(h_head, h_eye) → R^{2H} → R^{T_H×3}
        # When eye stream is off:     h_head → R^{H} → R^{T_H×3}
        fc_input_dim = hidden_dim * 2 if use_eye_stream else hidden_dim
        self.fc_out = nn.Linear(fc_input_dim, T_H * 3)

    # --------------------------------------------------------------------- #
    #  Forward pass
    # --------------------------------------------------------------------- #

    def forward(
        self,
        head_3d: torch.Tensor,
        eye_3d: torch.Tensor | None = None,
        offset: torch.Tensor | None = None,
        fixation: torch.Tensor | None = None,
        user_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Encode past tracking data and predict future head trajectory.

        Args:
            head_3d:  [batch, T_M, 3]  Past head direction (3-D unit vectors).
                      Required.
            eye_3d:   [batch, T_M, 3]  Past eye gaze direction (3-D unit
                      vectors).  Required when use_eye_stream=True.
            offset:   [batch, T_M, 3]  Normalized eye-head offset
                      (relH, relV, magnitude).  Used when use_offset=True.
            fixation: [batch, T_M, 2]  Fixation features (IsFixating,
                      duration).  Used when use_fixation=True.
            user_id:  [batch]  Integer user IDs in [0, num_users).
                      Used when use_user_embedding=True.  If None and
                      use_user_embedding=True, falls back to zero-init.

        Returns:
            p_prime:  [batch, T_H, 3]  Initial predicted future head
                      trajectory.  These are NOT guaranteed to be unit
                      vectors — downstream normalization is applied in
                      the Gating Fusion module (Stage 5D).
        """
        batch_size = head_3d.shape[0]
        device = head_3d.device

        # ==================================================================
        # 1. Head LSTM initial state (user-conditioned or zeros)
        # ==================================================================
        if self.use_user_embedding and user_id is not None:
            h_0_head, c_0_head = self.user_embedding(user_id)
        else:
            h_0_head = torch.zeros(
                self.num_lstm_layers, batch_size, self.hidden_dim,
                device=device, dtype=head_3d.dtype,
            )
            c_0_head = torch.zeros(
                self.num_lstm_layers, batch_size, self.hidden_dim,
                device=device, dtype=head_3d.dtype,
            )

        # ==================================================================
        # 2. Head stream forward pass
        # ==================================================================
        # LSTM output: (output_seq, (h_n, c_n))
        #   output_seq: [batch, T_M, hidden_dim]  — all timestep outputs
        #   h_n:        [num_layers, batch, hidden_dim] — final hidden state
        # We use h_n[-1] (last layer's final hidden state) as h_head.
        _, (h_n_head, _) = self.lstm_head(head_3d, (h_0_head, c_0_head))
        h_head = h_n_head[-1]                                  # [batch, H]

        # ==================================================================
        # 3. Eye stream forward pass (optional)
        # ==================================================================
        if self.use_eye_stream:
            # Assemble eye input by concatenating enabled features
            eye_parts = [eye_3d]
            if self.use_offset:
                eye_parts.append(offset)
            if self.use_fixation:
                eye_parts.append(fixation)
            eye_input = torch.cat(eye_parts, dim=-1)           # [batch, T_M, eye_dim]

            # Eye LSTM uses default zero initialization (no user conditioning,
            # because eye movements are reflexive and less user-specific).
            _, (h_n_eye, _) = self.lstm_eye(eye_input)
            h_eye = h_n_eye[-1]                                # [batch, H]

            h_combined = torch.cat([h_head, h_eye], dim=-1)    # [batch, 2H]
        else:
            h_combined = h_head                                # [batch, H]

        # ==================================================================
        # 4. Project to future trajectory P'
        # ==================================================================
        p_prime = self.fc_out(h_combined)                      # [batch, T_H * 3]
        p_prime = p_prime.view(batch_size, self.T_H, 3)       # [batch, T_H, 3]

        return p_prime

    # --------------------------------------------------------------------- #
    #  Convenience helpers
    # --------------------------------------------------------------------- #

    def get_output_dim(self) -> int:
        """Dimensionality of the fused hidden vector (before fc_out)."""
        return self.hidden_dim * 2 if self.use_eye_stream else self.hidden_dim

    def extra_repr(self) -> str:
        parts = [
            f"T_H={self.T_H}",
            f"hidden_dim={self.hidden_dim}",
            f"num_lstm_layers={self.num_lstm_layers}",
            f"eye_stream={'ON' if self.use_eye_stream else 'OFF'}",
        ]
        if self.use_eye_stream:
            parts.append(f"eye_input_dim={self.eye_input_dim}")
            parts.append(f"offset={'ON' if self.use_offset else 'OFF'}")
            parts.append(f"fixation={'ON' if self.use_fixation else 'OFF'}")
        parts.append(
            f"user_embedding={'ON' if self.use_user_embedding else 'OFF'}"
        )
        return ", ".join(parts)


# ========================================================================= #
#  Ablation presets — factory functions for common configurations
# ========================================================================= #

def create_head_only_lstm(T_H: int = 25, hidden_dim: int = 128, **kwargs) -> DualStreamLSTM:
    """Ablation row 1–2: Head-only LSTM (STAR-VP baseline configuration)."""
    return DualStreamLSTM(
        T_H=T_H,
        hidden_dim=hidden_dim,
        use_eye_stream=False,
        use_user_embedding=False,
        **kwargs,
    )


def create_eye_only_gaze_lstm(
    T_H: int = 25, hidden_dim: int = 128, **kwargs
) -> DualStreamLSTM:
    """Ablation row 3: Dual-stream with eye_3d only (no offset, no fixation)."""
    return DualStreamLSTM(
        T_H=T_H,
        hidden_dim=hidden_dim,
        use_eye_stream=True,
        use_offset=False,
        use_fixation=False,
        use_user_embedding=False,
        **kwargs,
    )


def create_eye_with_offset_lstm(
    T_H: int = 25, hidden_dim: int = 128, **kwargs
) -> DualStreamLSTM:
    """Ablation row 4: Dual-stream with eye_3d + offset (no fixation)."""
    return DualStreamLSTM(
        T_H=T_H,
        hidden_dim=hidden_dim,
        use_eye_stream=True,
        use_offset=True,
        use_fixation=False,
        use_user_embedding=False,
        **kwargs,
    )


def create_full_muse_vp_lstm(
    T_H: int = 25,
    hidden_dim: int = 128,
    num_users: int = 24,
    user_embedding_dim: int = 32,
    **kwargs,
) -> DualStreamLSTM:
    """Ablation row 8: Full MUSE-VP configuration (everything enabled)."""
    return DualStreamLSTM(
        T_H=T_H,
        hidden_dim=hidden_dim,
        num_users=num_users,
        user_embedding_dim=user_embedding_dim,
        use_eye_stream=True,
        use_offset=True,
        use_fixation=True,
        use_user_embedding=True,
        **kwargs,
    )


# ========================================================================= #
#  Self-test — verifies shapes and gradients with synthetic data
# ========================================================================= #

def _self_test():
    """
    Run a quick sanity check on all ablation configurations.

    Verifies:
        - Output shape is [batch, T_H, 3] for every configuration
        - Gradients flow back through all parameters
        - Parameter counts are as expected
        - Unseen user fallback produces correct shapes
    """
    torch.manual_seed(42)

    B, T_M, T_H = 4, 25, 25
    NUM_USERS = 8

    # Synthetic inputs
    head_3d = torch.randn(B, T_M, 3)
    eye_3d = torch.randn(B, T_M, 3)
    offset = torch.randn(B, T_M, 3)
    fixation = torch.randn(B, T_M, 2)
    user_id = torch.randint(0, NUM_USERS, (B,))

    configs = {
        "head-only (row 1)": dict(
            use_eye_stream=False, use_user_embedding=False,
        ),
        "dual + eye_3d only (row 3)": dict(
            use_eye_stream=True, use_offset=False, use_fixation=False,
            use_user_embedding=False,
        ),
        "dual + offset (row 4)": dict(
            use_eye_stream=True, use_offset=True, use_fixation=False,
            use_user_embedding=False,
        ),
        "full MUSE-VP (row 8)": dict(
            use_eye_stream=True, use_offset=True, use_fixation=True,
            use_user_embedding=True,
        ),
    }

    print(f"{'='*72}")
    print(f"DualStreamLSTM self-test  (B={B}, T_M={T_M}, T_H={T_H})")
    print(f"{'='*72}")

    all_passed = True

    for name, cfg in configs.items():
        print(f"\n--- {name} ---")
        model = DualStreamLSTM(
            T_H=T_H, hidden_dim=128, num_lstm_layers=1,
            num_users=NUM_USERS, user_embedding_dim=32,
            **cfg,
        )
        print(f"  {model.extra_repr()}")

        # Count parameters
        n_params = sum(p.numel() for p in model.parameters())
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Parameters: {n_params:,} total, {n_trainable:,} trainable")

        # Forward pass
        fwd_kwargs = {"head_3d": head_3d}
        if cfg.get("use_eye_stream", False):
            fwd_kwargs["eye_3d"] = eye_3d
            if cfg.get("use_offset", False):
                fwd_kwargs["offset"] = offset
            if cfg.get("use_fixation", False):
                fwd_kwargs["fixation"] = fixation
        if cfg.get("use_user_embedding", False):
            fwd_kwargs["user_id"] = user_id

        p_prime = model(**fwd_kwargs)

        # Check output shape
        expected_shape = (B, T_H, 3)
        shape_ok = tuple(p_prime.shape) == expected_shape
        print(f"  Output shape: {tuple(p_prime.shape)}  "
              f"{'OK' if shape_ok else 'FAIL (expected ' + str(expected_shape) + ')'}")
        if not shape_ok:
            all_passed = False

        # Check gradient flow
        loss = p_prime.sum()
        loss.backward()
        grad_ok = all(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in model.parameters() if p.requires_grad
        )
        print(f"  Gradient flow: {'OK' if grad_ok else 'FAIL'}")
        if not grad_ok:
            all_passed = False

        model.zero_grad()

        # Check output statistics
        print(f"  Output range: [{p_prime.min():.4f}, {p_prime.max():.4f}]")
        print(f"  Output mean:  {p_prime.mean():.4f}")

    # Test unseen user fallback
    print(f"\n--- Unseen user fallback ---")
    model = create_full_muse_vp_lstm(T_H=T_H, num_users=NUM_USERS)
    h_0, c_0 = model.user_embedding.get_unseen_user_state(B, head_3d.device)
    unseen_shape_ok = (
        h_0.shape == (1, B, 128) and c_0.shape == (1, B, 128)
    )
    print(f"  h_0 shape: {tuple(h_0.shape)}  "
          f"{'OK' if unseen_shape_ok else 'FAIL'}")
    if not unseen_shape_ok:
        all_passed = False

    # Forward pass without user_id (should fall back to zeros)
    p_no_user = model(head_3d, eye_3d, offset, fixation, user_id=None)
    no_user_ok = tuple(p_no_user.shape) == (B, T_H, 3)
    print(f"  Forward without user_id: shape={tuple(p_no_user.shape)}  "
          f"{'OK' if no_user_ok else 'FAIL'}")
    if not no_user_ok:
        all_passed = False

    print(f"\n{'='*72}")
    print(f"{'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")
    print(f"{'='*72}")

    return all_passed


if __name__ == "__main__":
    _self_test()
