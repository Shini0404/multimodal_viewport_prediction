"""
=============================================================================
Stage 5D: Face-Modulated Gating Fusion
=============================================================================

Produces the FINAL predicted head positions by learning a per-timestep,
per-coordinate gating between two upstream predictions:

    P'   (trajectory-only, from LSTM 5A)
    P''  (content+time aware, from Temporal Attention 5C)

Face expressions modulate the gate: surprise → trust content prediction,
passive → trust trajectory prediction.  The gating weights are NOT
constrained to sum to 1; the L2 normalization at the end projects the
result back onto the unit sphere.

Architecture (from MUSE_VP_FINAL_ARCHITECTURE.md):

    FACE EMBEDDING
    ──────────────
    F_raw  = [FaceActivity, BrowLower, JawDrop, EyesClosed, BrowRaise]  ∈ R^5
    F_face = ReLU(Linear_face(F_raw))                                    ∈ R^{d_f}

    GATING MLP
    ──────────
    C_f    = Concat(Flatten(P'), Flatten(P''), F_face)      ∈ R^{T_H×6 + d_f}
    hidden = ReLU(W_1 · C_f + b_1)                          ∈ R^{gating_hidden}
    G      = σ(W_2 · hidden + b_2)                          ∈ R^{T_H × 6}

    WEIGHTED COMBINATION
    ────────────────────
    Reshape G → [T_H, 6]
    W'  = G[:, :3]          gate for trajectory prediction
    W'' = G[:, 3:]          gate for content prediction

    P̂_raw = W' ⊗ P' + W'' ⊗ P''      (element-wise)
    P̂     = P̂_raw / ‖P̂_raw‖₂        (unit-sphere normalization)

    OUTPUTS
    ───────
    P̂    [B, T_H, 3]      FINAL predicted head positions (unit vectors)

Ablation support:
    use_face=True   → full MUSE-VP (rows 6–8 in ablation table)
    use_face=False  → STAR-VP gating or pre-face MUSE-VP (rows 2–5)
    When face is disabled the gating MLP still learns to balance P' and P''
    using only the two trajectory signals — no face modulation.

Hyperparameters (from architecture):
    T_H = 25, d_f = 16, gating_hidden = 128, face_raw_dim = 5
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FaceModulatedGatingFusion(nn.Module):
    """
    Face-Modulated Gating Fusion — learns a sigmoid gate that blends the
    trajectory-only prediction (P') with the content-aware prediction (P''),
    optionally conditioned on facial expression features.

    The gate produces 6 values per timestep (3 for P', 3 for P''), NOT
    constrained to sum to 1.  The final L2 normalization projects the
    blended result back onto the unit sphere, which is correct for the
    geodesic loss function.

    Args:
        T_H:             Number of future prediction timesteps.  Default 25.
        face_raw_dim:    Dimensionality of the raw face feature vector.
                         Default 5  (FaceActivity, BrowLower, JawDrop,
                         EyesClosed, BrowRaise).
        d_f:             Face embedding dimension.  Default 16.
        gating_hidden:   Hidden dimension of the gating MLP.  Default 128.
        use_face:        If True, include face features in the gating input.
                         Set False for STAR-VP baseline or ablation rows
                         without face modulation.  Default True.
    """

    VIEWPORT_DIM = 3   # P', P'': (x, y, z) on unit sphere

    def __init__(
        self,
        T_H: int = 25,
        face_raw_dim: int = 5,
        d_f: int = 16,
        gating_hidden: int = 128,
        use_face: bool = True,
    ):
        super().__init__()

        self.T_H = T_H
        self.face_raw_dim = face_raw_dim
        self.d_f = d_f
        self.gating_hidden = gating_hidden
        self.use_face = use_face

        # =================================================================
        # Face encoder:  F_raw [5] → F_face [d_f]
        # =================================================================
        if use_face:
            self.face_encoder = nn.Sequential(
                nn.Linear(face_raw_dim, d_f),
                nn.ReLU(),
            )

        # =================================================================
        # Gating MLP
        # =================================================================
        # Input: Concat(flat_P', flat_P'', [F_face])
        flat_pred_dim = T_H * self.VIEWPORT_DIM * 2   # T_H×3 for P' + T_H×3 for P''
        gate_input_dim = flat_pred_dim + (d_f if use_face else 0)
        gate_output_dim = T_H * self.VIEWPORT_DIM * 2  # T_H×6 → split into W', W''

        self.gate_fc1 = nn.Linear(gate_input_dim, gating_hidden)
        self.gate_fc2 = nn.Linear(gating_hidden, gate_output_dim)

    # ------------------------------------------------------------------- #
    #  Forward pass
    # ------------------------------------------------------------------- #

    def forward(
        self,
        p_prime: torch.Tensor,
        p_double_prime: torch.Tensor,
        face_raw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Blend trajectory and content predictions via learned gating.

        Args:
            p_prime:         [B, T_H, 3]  Trajectory prediction (from LSTM).
            p_double_prime:  [B, T_H, 3]  Content-aware prediction (from
                             Temporal Attention).
            face_raw:        [B, 5]       Raw face features (one vector per
                             sample, NOT per-timestep).
                             Required when use_face=True.

        Returns:
            p_hat:  [B, T_H, 3]  Final predicted head positions (unit vectors).
        """
        B = p_prime.shape[0]

        # ==================================================================
        # 1. Flatten both predictions
        # ==================================================================
        flat_p  = p_prime.reshape(B, -1)          # [B, T_H×3]
        flat_pp = p_double_prime.reshape(B, -1)   # [B, T_H×3]

        # ==================================================================
        # 2. Build gating input  C_f
        # ==================================================================
        parts = [flat_p, flat_pp]

        if self.use_face:
            if face_raw is not None:
                f_face = self.face_encoder(face_raw)     # [B, d_f]
            else:
                f_face = torch.zeros(
                    B, self.d_f,
                    device=p_prime.device, dtype=p_prime.dtype,
                )
            parts.append(f_face)

        c_f = torch.cat(parts, dim=-1)                   # [B, gate_input_dim]

        # ==================================================================
        # 3. Gating MLP → sigmoid gates
        # ==================================================================
        hidden = torch.relu(self.gate_fc1(c_f))           # [B, gating_hidden]
        G = torch.sigmoid(self.gate_fc2(hidden))           # [B, T_H×6]

        # ==================================================================
        # 4. Split into per-prediction weights
        # ==================================================================
        G = G.reshape(B, self.T_H, self.VIEWPORT_DIM * 2) # [B, T_H, 6]
        w_prime     = G[:, :, :self.VIEWPORT_DIM]          # [B, T_H, 3]
        w_dbl_prime = G[:, :, self.VIEWPORT_DIM:]          # [B, T_H, 3]

        # ==================================================================
        # 5. Weighted combination
        # ==================================================================
        p_hat_raw = w_prime * p_prime + w_dbl_prime * p_double_prime  # [B, T_H, 3]

        # ==================================================================
        # 6. Project back onto the unit sphere
        # ==================================================================
        p_hat = F.normalize(p_hat_raw, p=2, dim=-1)       # [B, T_H, 3]

        return p_hat

    # ------------------------------------------------------------------- #
    #  Helpers
    # ------------------------------------------------------------------- #

    def extra_repr(self) -> str:
        return (
            f"T_H={self.T_H}, d_f={self.d_f}, "
            f"gating_hidden={self.gating_hidden}, "
            f"face={'ON' if self.use_face else 'OFF'}"
        )


# ========================================================================= #
#  Self-test
# ========================================================================= #

def _self_test():
    """
    Verify shapes, gradients, parameter counts, and key properties.
    """
    torch.manual_seed(42)

    B, T_H = 4, 25
    d_f, gating_hidden = 16, 128

    # Synthetic inputs
    p_prime = torch.randn(B, T_H, 3)
    p_prime = F.normalize(p_prime, dim=-1)
    p_double_prime = torch.randn(B, T_H, 3)
    p_double_prime = F.normalize(p_double_prime, dim=-1)
    face_raw = torch.rand(B, 5)   # face features in [0, 1]

    configs = {
        "MUSE-VP (with face)":    dict(use_face=True),
        "STAR-VP (without face)": dict(use_face=False),
    }

    # Expected parameter counts (hand-calculated)
    #
    # WITH FACE (use_face=True):
    #   face_encoder:
    #     Linear(5→16): 5×16 + 16 = 96
    #   gate_fc1: Linear(166→128): 166×128 + 128 = 21,248 + 128 = 21,376
    #   gate_fc2: Linear(128→150): 128×150 + 150 = 19,200 + 150 = 19,350
    #   TOTAL: 96 + 21,376 + 19,350 = 40,822
    #
    # WITHOUT FACE (use_face=False):
    #   gate_fc1: Linear(150→128): 150×128 + 128 = 19,200 + 128 = 19,328
    #   gate_fc2: Linear(128→150): 128×150 + 150 = 19,200 + 150 = 19,350
    #   TOTAL: 19,328 + 19,350 = 38,678

    expected_params = {
        "MUSE-VP (with face)":    40_822,
        "STAR-VP (without face)": 38_678,
    }

    print(f"{'='*72}")
    print(f"FaceModulatedGatingFusion self-test")
    print(f"  B={B}, T_H={T_H}, d_f={d_f}, gating_hidden={gating_hidden}")
    print(f"{'='*72}")

    all_passed = True

    for name, cfg in configs.items():
        print(f"\n--- {name} ---")
        model = FaceModulatedGatingFusion(
            T_H=T_H, d_f=d_f, gating_hidden=gating_hidden, **cfg,
        )
        print(f"  {model.extra_repr()}")

        n_params = sum(p.numel() for p in model.parameters())
        expected = expected_params[name]
        count_ok = n_params == expected
        print(f"  Parameters: {n_params:,}  expected {expected:,}  "
              f"{'OK' if count_ok else 'FAIL'}")
        if not count_ok:
            all_passed = False

        # Forward pass
        face_arg = face_raw if cfg["use_face"] else None
        p_hat = model(p_prime, p_double_prime, face_arg)

        # Shape check
        shape_ok = tuple(p_hat.shape) == (B, T_H, 3)
        print(f"  Output shape: {tuple(p_hat.shape)}  "
              f"{'OK' if shape_ok else 'FAIL'}")
        if not shape_ok:
            all_passed = False

        # Unit vector check (every output vector should have ||v|| ≈ 1)
        norms = p_hat.norm(dim=-1)
        unit_ok = torch.allclose(norms, torch.ones_like(norms), atol=1e-6)
        print(f"  Unit vectors: norms in [{norms.min():.6f}, {norms.max():.6f}]  "
              f"{'OK' if unit_ok else 'FAIL'}")
        if not unit_ok:
            all_passed = False

        # Gradient flow
        loss = p_hat.sum()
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
        nan_ok = not (torch.isnan(p_hat).any() or torch.isinf(p_hat).any())
        print(f"  NaN/Inf check: {'OK' if nan_ok else 'FAIL'}")
        if not nan_ok:
            all_passed = False

    # ------------------------------------------------------------------ #
    # Test: face-enabled model with face_raw=None (fallback to zeros)
    # ------------------------------------------------------------------ #
    print(f"\n--- Face-enabled, no face provided (fallback) ---")
    model = FaceModulatedGatingFusion(T_H=T_H, d_f=d_f, use_face=True)
    p_hat_no_face = model(p_prime, p_double_prime, face_raw=None)
    fb_shape_ok = tuple(p_hat_no_face.shape) == (B, T_H, 3)
    fb_unit_ok = torch.allclose(
        p_hat_no_face.norm(dim=-1),
        torch.ones(B, T_H),
        atol=1e-6,
    )
    print(f"  Shape: {tuple(p_hat_no_face.shape)}  "
          f"{'OK' if fb_shape_ok else 'FAIL'}")
    print(f"  Unit vectors: {'OK' if fb_unit_ok else 'FAIL'}")
    if not (fb_shape_ok and fb_unit_ok):
        all_passed = False

    # ------------------------------------------------------------------ #
    # Test: face features influence the output
    # ------------------------------------------------------------------ #
    print(f"\n--- Face modulation effect ---")
    model = FaceModulatedGatingFusion(T_H=T_H, d_f=d_f, use_face=True)
    with torch.no_grad():
        face_a = torch.zeros(B, 5)                    # passive face
        face_b = torch.ones(B, 5)                     # active face
        out_a = model(p_prime, p_double_prime, face_a)
        out_b = model(p_prime, p_double_prime, face_b)
    face_diff = (out_a - out_b).abs().sum().item()
    face_ok = face_diff > 1e-6
    print(f"  Different faces → different output: "
          f"diff={face_diff:.4f}  {'OK' if face_ok else 'FAIL'}")
    if not face_ok:
        all_passed = False

    # ------------------------------------------------------------------ #
    # Test: initial gate values should be near 0.5 (unbiased)
    # ------------------------------------------------------------------ #
    print(f"\n--- Initial gate bias ---")
    model = FaceModulatedGatingFusion(T_H=T_H, d_f=d_f, use_face=True)
    with torch.no_grad():
        hidden = torch.relu(model.gate_fc1(
            torch.zeros(1, T_H * 6 + d_f)
        ))
        G = torch.sigmoid(model.gate_fc2(hidden))
    G_mean = G.mean().item()
    bias_ok = 0.3 < G_mean < 0.7
    print(f"  Mean gate (zero input): {G_mean:.4f}  "
          f"{'OK' if bias_ok else 'WARN — expected near 0.5'}")

    # ------------------------------------------------------------------ #
    # Test: identical P' and P'' → output stays close to input direction
    # ------------------------------------------------------------------ #
    # Per-coordinate gating means the direction gets slightly distorted
    # (each of x, y, z receives a different gate weight), so exact equality
    # is NOT expected.  We check that the cosine similarity remains very
    # high, confirming the blending is sensible.
    print(f"\n--- Identical predictions (P' == P'') ---")
    model = FaceModulatedGatingFusion(T_H=T_H, use_face=False)
    p_unit = F.normalize(torch.randn(2, T_H, 3), dim=-1)
    with torch.no_grad():
        out = model(p_unit, p_unit)
    cos_sim = (out * p_unit).sum(dim=-1)         # dot product of unit vecs
    min_cos = cos_sim.min().item()
    ident_ok = min_cos > 0.95
    print(f"  P'==P'' cosine similarity: min={min_cos:.6f}  "
          f"{'OK' if ident_ok else 'FAIL'}")
    if not ident_ok:
        all_passed = False

    # ------------------------------------------------------------------ #
    # Test: variable T_H
    # ------------------------------------------------------------------ #
    print(f"\n--- Variable T_H ---")
    for test_T_H in [1, 5, 50]:
        m = FaceModulatedGatingFusion(T_H=test_T_H, use_face=True)
        p1 = F.normalize(torch.randn(2, test_T_H, 3), dim=-1)
        p2 = F.normalize(torch.randn(2, test_T_H, 3), dim=-1)
        f = torch.rand(2, 5)
        out = m(p1, p2, f)
        var_ok = (
            tuple(out.shape) == (2, test_T_H, 3)
            and torch.allclose(out.norm(dim=-1), torch.ones(2, test_T_H), atol=1e-6)
        )
        print(f"  T_H={test_T_H:>3}: shape={tuple(out.shape)}, "
              f"unit_vec={'OK' if var_ok else 'FAIL'}")
        if not var_ok:
            all_passed = False

    print(f"\n{'='*72}")
    print(f"{'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")
    print(f"{'='*72}")
    return all_passed


if __name__ == "__main__":
    _self_test()
