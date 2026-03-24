"""
=============================================================================
Stage 5E: User Personalization Embedding
=============================================================================

Learns a per-user personality vector that conditions the head LSTM's initial
hidden and cell states, allowing the model to adapt its predictions to
individual viewing behavior patterns.

Architecture (from MUSE_VP_FINAL_ARCHITECTURE.md):

    user_id (int, 0..N-1)
        │
        ▼
    nn.Embedding(N, d_u)          N = num_users, d_u = 32
        │
        ▼
    u_k ∈ R^{d_u}                 learned personality vector
        │
    ┌───┴───┐
    ▼       ▼
  Linear  Linear
  d_u→H   d_u→H                   H = hidden_dim = 128
  +tanh   +tanh
    │       │
    ▼       ▼
  h_0     c_0                      initial states for LSTM_head

Equations:
    u_k = EmbeddingTable[user_id]           u_k ∈ R^{d_u}
    h_0 = tanh(W_h · u_k + b_h)            h_0 ∈ R^{H}
    c_0 = tanh(W_c · u_k + b_c)            c_0 ∈ R^{H}

For unseen users at test time:
    u_unknown = mean(u_1, u_2, ..., u_N)    average of all known embeddings
=============================================================================
"""

import torch
import torch.nn as nn


class UserEmbedding(nn.Module):
    """
    Per-user learned embedding that produces LSTM initial states.

    Each user gets a d_u-dimensional personality vector learned during training.
    Two separate linear projections with tanh activation map this vector to the
    initial hidden state (h_0) and cell state (c_0) for the head LSTM.

    The tanh bounds the initial states to [-1, 1], matching the LSTM's internal
    state range and preventing initialization from dominating learned dynamics.

    Args:
        num_users:     Total number of known users (N). Determines the size of
                       the embedding lookup table.
        embedding_dim: Dimensionality of the user personality vector (d_u).
                       Default: 32 (small because few users).
        hidden_dim:    LSTM hidden state dimensionality (H). Must match the
                       head LSTM's hidden_dim. Default: 128.
        num_layers:    Number of LSTM layers. The same user conditioning is
                       applied to all layers. Default: 1.
    """

    def __init__(
        self,
        num_users: int,
        embedding_dim: int = 32,
        hidden_dim: int = 128,
        num_layers: int = 1,
    ):
        super().__init__()
        self.num_users = num_users
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Lookup table: user_id → personality vector u_k ∈ R^{d_u}
        self.embedding = nn.Embedding(num_users, embedding_dim)

        # Projection: u_k → h_0  (tanh applied in forward)
        self.fc_h0 = nn.Linear(embedding_dim, hidden_dim)

        # Projection: u_k → c_0  (tanh applied in forward)
        self.fc_c0 = nn.Linear(embedding_dim, hidden_dim)

        self._init_weights()

    def _init_weights(self):
        """
        Initialize embedding vectors from a small normal distribution.

        Small init ensures user embeddings start near zero (near the "average
        user"), allowing the model to learn user-specific deviations gradually.
        The projection layers use PyTorch's default Kaiming uniform.
        """
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)

    def forward(
        self, user_id: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Look up user embedding and produce LSTM initial states.

        Args:
            user_id: [batch] LongTensor of user indices in [0, num_users).

        Returns:
            h_0: [num_layers, batch, hidden_dim]  initial hidden state
            c_0: [num_layers, batch, hidden_dim]  initial cell state
        """
        u_k = self.embedding(user_id)                          # [batch, d_u]
        h_0 = torch.tanh(self.fc_h0(u_k))                     # [batch, H]
        c_0 = torch.tanh(self.fc_c0(u_k))                     # [batch, H]

        # LSTM expects state shape (num_layers, batch, hidden_dim).
        # Expand across layers so every layer receives user conditioning.
        h_0 = h_0.unsqueeze(0).expand(self.num_layers, -1, -1).contiguous()
        c_0 = c_0.unsqueeze(0).expand(self.num_layers, -1, -1).contiguous()

        return h_0, c_0

    def get_unseen_user_state(
        self, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Produce initial states for users not seen during training.

        Uses the mean of all learned user embeddings as a "generic user"
        personality, then projects through the same fc_h0 / fc_c0 layers.

        Args:
            batch_size: Number of samples in the batch.
            device:     Target device for the output tensors.

        Returns:
            h_0: [num_layers, batch_size, hidden_dim]
            c_0: [num_layers, batch_size, hidden_dim]
        """
        # Average personality across all known users
        u_mean = self.embedding.weight.mean(dim=0)             # [d_u]
        h_0 = torch.tanh(self.fc_h0(u_mean))                  # [H]
        c_0 = torch.tanh(self.fc_c0(u_mean))                  # [H]

        # Expand to (num_layers, batch_size, H)
        h_0 = h_0.unsqueeze(0).unsqueeze(1).expand(
            self.num_layers, batch_size, -1
        ).contiguous()
        c_0 = c_0.unsqueeze(0).unsqueeze(1).expand(
            self.num_layers, batch_size, -1
        ).contiguous()

        return h_0.to(device), c_0.to(device)

    def extra_repr(self) -> str:
        return (
            f"num_users={self.num_users}, embedding_dim={self.embedding_dim}, "
            f"hidden_dim={self.hidden_dim}, num_layers={self.num_layers}"
        )


# ========================================================================= #
#  Self-test
# ========================================================================= #

def _self_test():
    """
    Verify shapes, gradients, parameter counts, and key properties.
    """
    torch.manual_seed(42)

    num_users, d_u, H, n_layers = 24, 32, 128, 1
    B = 4

    print(f"{'='*72}")
    print(f"UserEmbedding self-test")
    print(f"  num_users={num_users}, d_u={d_u}, H={H}, num_layers={n_layers}")
    print(f"{'='*72}")

    all_passed = True
    model = UserEmbedding(num_users, d_u, H, n_layers)
    print(f"  {model.extra_repr()}")

    # ------------------------------------------------------------------ #
    # Parameter count
    # ------------------------------------------------------------------ #
    n_params = sum(p.numel() for p in model.parameters())
    # Embedding: 24 × 32 = 768
    # fc_h0: Linear(32→128) = 32×128 + 128 = 4,224
    # fc_c0: Linear(32→128) = 32×128 + 128 = 4,224
    # Total: 768 + 4,224 + 4,224 = 9,216
    expected = 9_216
    count_ok = n_params == expected
    print(f"\n  Parameters: {n_params:,}  expected {expected:,}  "
          f"{'OK' if count_ok else 'FAIL'}")
    if not count_ok:
        all_passed = False

    # ------------------------------------------------------------------ #
    # Forward pass — shape checks
    # ------------------------------------------------------------------ #
    user_ids = torch.randint(0, num_users, (B,))
    h_0, c_0 = model(user_ids)

    h_shape_ok = tuple(h_0.shape) == (n_layers, B, H)
    c_shape_ok = tuple(c_0.shape) == (n_layers, B, H)
    print(f"  h_0 shape: {tuple(h_0.shape)}  "
          f"{'OK' if h_shape_ok else 'FAIL'}")
    print(f"  c_0 shape: {tuple(c_0.shape)}  "
          f"{'OK' if c_shape_ok else 'FAIL'}")
    if not (h_shape_ok and c_shape_ok):
        all_passed = False

    # ------------------------------------------------------------------ #
    # tanh bounds — output must be in [-1, 1]
    # ------------------------------------------------------------------ #
    h_bound_ok = h_0.abs().max().item() <= 1.0
    c_bound_ok = c_0.abs().max().item() <= 1.0
    print(f"  h_0 range: [{h_0.min():.4f}, {h_0.max():.4f}]  "
          f"{'OK' if h_bound_ok else 'FAIL'}")
    print(f"  c_0 range: [{c_0.min():.4f}, {c_0.max():.4f}]  "
          f"{'OK' if c_bound_ok else 'FAIL'}")
    if not (h_bound_ok and c_bound_ok):
        all_passed = False

    # ------------------------------------------------------------------ #
    # Gradient flow
    # ------------------------------------------------------------------ #
    loss = h_0.sum() + c_0.sum()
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
    # User-specific: different user IDs → different states
    # ------------------------------------------------------------------ #
    with torch.no_grad():
        h_a, c_a = model(torch.tensor([0]))
        h_b, c_b = model(torch.tensor([1]))
    diff = (h_a - h_b).abs().sum().item() + (c_a - c_b).abs().sum().item()
    user_diff_ok = diff > 1e-6
    print(f"  Different users → different states: diff={diff:.4f}  "
          f"{'OK' if user_diff_ok else 'FAIL'}")
    if not user_diff_ok:
        all_passed = False

    # ------------------------------------------------------------------ #
    # Same user ID → identical states (deterministic)
    # ------------------------------------------------------------------ #
    with torch.no_grad():
        h_1, c_1 = model(torch.tensor([5, 5]))
    same_ok = (
        torch.allclose(h_1[:, 0], h_1[:, 1])
        and torch.allclose(c_1[:, 0], c_1[:, 1])
    )
    print(f"  Same user → identical states: {'OK' if same_ok else 'FAIL'}")
    if not same_ok:
        all_passed = False

    # ------------------------------------------------------------------ #
    # Unseen user fallback
    # ------------------------------------------------------------------ #
    device = torch.device("cpu")
    h_unseen, c_unseen = model.get_unseen_user_state(B, device)

    unseen_h_ok = tuple(h_unseen.shape) == (n_layers, B, H)
    unseen_c_ok = tuple(c_unseen.shape) == (n_layers, B, H)
    print(f"  Unseen h_0 shape: {tuple(h_unseen.shape)}  "
          f"{'OK' if unseen_h_ok else 'FAIL'}")
    print(f"  Unseen c_0 shape: {tuple(c_unseen.shape)}  "
          f"{'OK' if unseen_c_ok else 'FAIL'}")
    if not (unseen_h_ok and unseen_c_ok):
        all_passed = False

    # Unseen user states should be bounded by tanh
    unseen_bound_ok = (
        h_unseen.abs().max().item() <= 1.0
        and c_unseen.abs().max().item() <= 1.0
    )
    print(f"  Unseen tanh bounds: {'OK' if unseen_bound_ok else 'FAIL'}")
    if not unseen_bound_ok:
        all_passed = False

    # All batch elements of unseen user should be identical
    unseen_ident_ok = (
        torch.allclose(h_unseen[:, 0], h_unseen[:, 1])
        and torch.allclose(c_unseen[:, 0], c_unseen[:, 1])
    )
    print(f"  Unseen batch consistency: "
          f"{'OK' if unseen_ident_ok else 'FAIL'}")
    if not unseen_ident_ok:
        all_passed = False

    # ------------------------------------------------------------------ #
    # Multi-layer support (num_layers=2)
    # ------------------------------------------------------------------ #
    print(f"\n--- Multi-layer (num_layers=2) ---")
    model_ml = UserEmbedding(num_users, d_u, H, num_layers=2)
    h_ml, c_ml = model_ml(user_ids)
    ml_shape_ok = (
        tuple(h_ml.shape) == (2, B, H)
        and tuple(c_ml.shape) == (2, B, H)
    )
    print(f"  h_0 shape: {tuple(h_ml.shape)}  "
          f"{'OK' if ml_shape_ok else 'FAIL'}")
    if not ml_shape_ok:
        all_passed = False

    # Both layers should receive the same user conditioning
    ml_equal_ok = (
        torch.allclose(h_ml[0], h_ml[1])
        and torch.allclose(c_ml[0], c_ml[1])
    )
    print(f"  Layer 0 == Layer 1: {'OK' if ml_equal_ok else 'FAIL'}")
    if not ml_equal_ok:
        all_passed = False

    n_ml = sum(p.numel() for p in model_ml.parameters())
    # Same params regardless of num_layers (expand, not new params)
    ml_param_ok = n_ml == expected
    print(f"  Parameters (same as 1-layer): {n_ml:,}  "
          f"{'OK' if ml_param_ok else 'FAIL'}")
    if not ml_param_ok:
        all_passed = False

    print(f"\n{'='*72}")
    print(f"{'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")
    print(f"{'='*72}")
    return all_passed


if __name__ == "__main__":
    _self_test()
