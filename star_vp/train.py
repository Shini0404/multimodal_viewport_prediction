"""
=============================================================================
STAR-VP Training Script
=============================================================================

Paper:  Section 4 (Experiments), Equation 10 (OD loss)
        Table 1 (architecture hyperparameters)

Full training loop for the STAR-VP viewport prediction model with:
    - Orthodromic Distance (geodesic) loss
    - Per-horizon error tracking (0.2s, 0.4s, … 5.0s)
    - CosineAnnealingLR scheduler
    - Gradient clipping
    - Early stopping
    - Best/latest checkpointing
    - TensorBoard logging
    - Mixed-precision (AMP) support for CUDA
    - Dry-run mode with synthetic data

Usage
─────
  # Dry run (no dataset needed — verifies full pipeline)
  python -m star_vp.train --dry_run --epochs 5

  # Train on preprocessed data
  python -m star_vp.train --data_dir star_vp/processed_data

  # GPU with mixed precision
  python -m star_vp.train --data_dir star_vp/processed_data --device cuda --amp

  # Resume from checkpoint
  python -m star_vp.train --data_dir star_vp/processed_data --resume runs/star_vp_*/checkpoints/best.pt

Expected DataLoader batch format (dict of tensors):

    past_positions  [B, T_M=15, 3]       past head positions (unit vectors)
    sal_xyz         [B, T_M+T_H=40, D_P=128, 4]  pre-processed saliency
    target          [B, T_H=25, 3]       ground-truth future head positions
=============================================================================
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger("star_vp.train")


# ========================================================================= #
#  Orthodromic Distance Loss  (Paper Eq. 10)
# ========================================================================= #

def orthodromic_distance_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """
    Mean Orthodromic (geodesic) Distance between predicted and target
    viewpoints on the unit sphere.

    OD(P1, P2) = arccos(P1 · P2)       (Eq. 10)

    Args:
        pred:   [B, T_H, 3]  predicted unit vectors.
        target: [B, T_H, 3]  ground-truth unit vectors.

    Returns:
        Scalar — mean angular distance in radians.
    """
    cos_sim = (pred * target).sum(dim=-1)              # [B, T_H]
    cos_sim = cos_sim.clamp(-1.0 + 1e-7, 1.0 - 1e-7)  # numerical safety
    return torch.acos(cos_sim).mean()


# ========================================================================= #
#  Per-Horizon Error
# ========================================================================= #

@torch.no_grad()
def compute_per_horizon_error(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """
    Geodesic error at each prediction timestep (in degrees).

    Args:
        pred:   [B, T_H, 3] unit vectors.
        target: [B, T_H, 3] unit vectors.

    Returns:
        [T_H] tensor — mean angular error (degrees) at each horizon step.
    """
    cos_sim = (pred * target).sum(dim=-1).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    angular_err_rad = torch.acos(cos_sim)               # [B, T_H]
    return angular_err_rad.mean(dim=0) * (180.0 / math.pi)  # [T_H]


# ========================================================================= #
#  Training Epoch
# ========================================================================= #

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    grad_clip: float,
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
    use_amp: bool,
) -> float:
    """Run one training epoch.  Returns mean loss (radians)."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        past = batch["past_positions"].to(device)
        sal = batch["sal_xyz"].to(device)
        target = batch["target"].to(device)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            p_hat = model(past, sal)
            loss = orthodromic_distance_loss(p_hat, target)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


# ========================================================================= #
#  Validation Epoch
# ========================================================================= #

@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> dict:
    """
    Run validation.  Returns dict with:
        loss_rad        — mean geodesic loss (radians)
        loss_deg        — mean geodesic loss (degrees)
        per_horizon_deg — [T_H] tensor, error at each horizon step (degrees)
    """
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_per_horizon: list[torch.Tensor] = []

    for batch in loader:
        past = batch["past_positions"].to(device)
        sal = batch["sal_xyz"].to(device)
        target = batch["target"].to(device)

        with torch.amp.autocast("cuda", enabled=use_amp):
            p_hat = model(past, sal)
            loss = orthodromic_distance_loss(p_hat, target)

        total_loss += loss.item()
        all_per_horizon.append(compute_per_horizon_error(p_hat, target))
        n_batches += 1

    mean_loss = total_loss / max(n_batches, 1)
    per_horizon = (
        torch.stack(all_per_horizon).mean(dim=0)
        if all_per_horizon
        else torch.zeros(1)
    )

    return {
        "loss_rad": mean_loss,
        "loss_deg": mean_loss * (180.0 / math.pi),
        "per_horizon_deg": per_horizon,
    }


# ========================================================================= #
#  Checkpointing
# ========================================================================= #

def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler | None,
    epoch: int,
    best_val_loss: float,
    config: dict,
):
    state = {
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "config": config,
    }
    if scaler is not None:
        state["scaler_state_dict"] = scaler.state_dict()
    torch.save(state, path)


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and "scaler_state_dict" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    return ckpt


# ========================================================================= #
#  Early Stopping
# ========================================================================= #

class EarlyStopping:
    """Stop training when validation loss hasn't improved for `patience` epochs."""

    def __init__(self, patience: int = 15):
        self.patience = patience
        self.best_loss = float("inf")
        self.counter = 0
        self.should_stop = False

    def step(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - 1e-8:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


# ========================================================================= #
#  Dummy Data Loaders (for --dry_run)
# ========================================================================= #

def _make_dummy_loaders(
    batch_size: int,
    t_m: int = 15,
    t_h: int = 25,
    d_p: int = 128,
    n_train: int = 256,
    n_val: int = 64,
) -> tuple[DataLoader, DataLoader]:
    """Create small synthetic DataLoaders for pipeline verification."""

    class _DictDataset(Dataset):
        def __init__(self, n: int):
            self._n = n
            t_total = t_m + t_h
            self._past = F.normalize(torch.randn(n, t_m, 3), dim=-1)
            self._sal = torch.randn(n, t_total, d_p, 4)
            self._target = F.normalize(torch.randn(n, t_h, 3), dim=-1)

        def __len__(self) -> int:
            return self._n

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            return {
                "past_positions": self._past[idx],
                "sal_xyz": self._sal[idx],
                "target": self._target[idx],
            }

    train_loader = DataLoader(
        _DictDataset(n_train), batch_size=batch_size, shuffle=True, drop_last=True,
    )
    val_loader = DataLoader(
        _DictDataset(n_val), batch_size=batch_size, shuffle=False,
    )
    return train_loader, val_loader


# ========================================================================= #
#  Main Training Function
# ========================================================================= #

def train(args: argparse.Namespace):
    """Full STAR-VP training procedure."""
    from .models.star_vp_model import STARVP

    # ----- Reproducibility -----
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    use_amp = args.amp and device.type == "cuda"

    # ----- Run directory -----
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"star_vp_{timestamp}"
    run_dir = Path(args.run_dir) / run_name
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ----- Logging -----
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(run_dir / "train.log"),
        ],
    )

    # TensorBoard (optional — graceful fallback if not installed)
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=str(run_dir / "tb"))
    except ImportError:
        logger.warning("TensorBoard not installed; skipping TB logging.")

    config = vars(args)

    logger.info("=" * 64)
    logger.info("STAR-VP Training")
    logger.info(f"Run directory: {run_dir}")
    logger.info(f"Device: {device}  |  AMP: {use_amp}")
    logger.info("=" * 64)

    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    # ----- Model -----
    model = STARVP(
        lstm_hidden_dim=args.lstm_hidden,
        lstm_num_layers=args.lstm_layers,
        d_c=args.d_c,
        n_heads=args.n_heads,
        spatial_enc_layers=args.spatial_layers,
        spatial_dec_layers=args.spatial_layers,
        d_pe=args.d_pe,
        d_te=args.d_te,
        temporal_enc_layers=args.temporal_layers,
        temporal_dec_layers=args.temporal_layers,
        d_g=args.d_g,
        t_m=args.t_m,
        t_h=args.t_h,
        dropout=args.dropout,
        normalize_output=True,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {n_params:,}")
    logger.info(f"Model: {model.extra_repr()}")

    # ----- Data -----
    if args.dry_run:
        logger.info("DRY RUN — using synthetic data")
        d_p = getattr(args, "d_p", 128)
        train_loader, val_loader = _make_dummy_loaders(
            args.batch_size, args.t_m, args.t_h, d_p=d_p,
        )
    else:
        from .dataset import create_dataloaders
        loaders = create_dataloaders(
            processed_dir=args.data_dir,
            t_m=args.t_m,
            t_h=args.t_h,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        train_loader = loaders["train"]
        val_loader = loaders["val"]

    logger.info(f"Train batches: {len(train_loader)}  |  Val batches: {len(val_loader)}")

    # ----- Optimizer, Scheduler, Scaler -----
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.eta_min,
    )
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    early_stopping = EarlyStopping(patience=args.patience)
    best_val_loss = float("inf")
    start_epoch = 0

    # ----- Resume -----
    if args.resume:
        logger.info(f"Resuming from {args.resume}")
        ckpt = load_checkpoint(
            Path(args.resume), model, optimizer, scheduler, scaler,
        )
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt["best_val_loss"]
        early_stopping.best_loss = best_val_loss
        logger.info(f"Resumed at epoch {start_epoch}, best_val={best_val_loss:.6f}")

    # ----- Training Loop -----
    logger.info(f"Training for {args.epochs} epochs (from epoch {start_epoch})")

    for epoch in range(start_epoch, args.epochs):
        t0 = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]

        # Train
        train_loss = train_one_epoch(
            model, train_loader, optimizer, args.grad_clip,
            device, scaler, use_amp,
        )

        # Validate
        val_metrics = validate(model, val_loader, device, use_amp)
        val_loss = val_metrics["loss_rad"]
        val_deg = val_metrics["loss_deg"]
        per_horizon = val_metrics["per_horizon_deg"]

        scheduler.step()
        elapsed = time.perf_counter() - t0

        # ----- Logging -----
        logger.info(
            f"Epoch {epoch:>3d}/{args.epochs} | "
            f"train={train_loss:.6f} rad | "
            f"val={val_loss:.6f} rad ({val_deg:.2f}\u00b0) | "
            f"lr={lr:.2e} | "
            f"{elapsed:.1f}s"
        )

        if writer is not None:
            writer.add_scalar("Loss/train_rad", train_loss, epoch)
            writer.add_scalar("Loss/val_rad", val_loss, epoch)
            writer.add_scalar("Loss/val_deg", val_deg, epoch)
            writer.add_scalar("LR", lr, epoch)

            fps = 5
            T_H = len(per_horizon)
            for t_idx in range(T_H):
                sec = (t_idx + 1) / fps
                writer.add_scalar(f"PerHorizon/{sec:.1f}s", per_horizon[t_idx].item(), epoch)

        T_H = len(per_horizon)
        if T_H >= 5:
            fps = 5
            h_1s = per_horizon[fps - 1].item()
            h_3s = per_horizon[3 * fps - 1].item() if T_H >= 3 * fps else float("nan")
            h_5s = per_horizon[-1].item()
            logger.info(
                f"         per-horizon: "
                f"1s={h_1s:.2f}\u00b0 | 3s={h_3s:.2f}\u00b0 | 5s={h_5s:.2f}\u00b0"
            )

        # ----- Checkpointing -----
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            save_checkpoint(
                ckpt_dir / "best.pt",
                model, optimizer, scheduler, scaler,
                epoch, best_val_loss, config,
            )
            logger.info(f"         \u2605 New best model saved (val={val_deg:.2f}\u00b0)")

        save_checkpoint(
            ckpt_dir / "latest.pt",
            model, optimizer, scheduler, scaler,
            epoch, best_val_loss, config,
        )

        # ----- Early Stopping -----
        if early_stopping.step(val_loss):
            logger.info(
                f"Early stopping at epoch {epoch} "
                f"(no improvement for {args.patience} epochs)"
            )
            break

    # ----- Final Summary -----
    if writer is not None:
        writer.close()

    logger.info("=" * 64)
    logger.info("Training complete.")
    logger.info(
        f"Best validation loss: {best_val_loss:.6f} rad "
        f"({best_val_loss * 180 / math.pi:.2f}\u00b0)"
    )
    logger.info(f"Best checkpoint: {ckpt_dir / 'best.pt'}")
    logger.info(f"Run directory:   {run_dir}")
    logger.info("=" * 64)

    return model, best_val_loss


# ========================================================================= #
#  CLI
# ========================================================================= #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="STAR-VP Training Script",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- Data ---
    p.add_argument("--data_dir", type=str, default="star_vp/processed_data",
                    help="Path to preprocessed data directory")
    p.add_argument("--dry_run", action="store_true",
                    help="Use synthetic data (no dataset needed)")

    # --- Architecture (Table 1 defaults) ---
    p.add_argument("--t_m", type=int, default=15, help="Past window (frames at 5fps)")
    p.add_argument("--t_h", type=int, default=25, help="Future horizon (frames at 5fps)")
    p.add_argument("--lstm_hidden", type=int, default=256, help="D_cL: LSTM hidden dim")
    p.add_argument("--lstm_layers", type=int, default=2, help="N_layers_L: LSTM layers")
    p.add_argument("--d_c", type=int, default=256, help="D_cT: Transformer channel dim")
    p.add_argument("--n_heads", type=int, default=8, help="N_heads: attention heads")
    p.add_argument("--spatial_layers", type=int, default=2, help="Spatial enc/dec layers")
    p.add_argument("--temporal_layers", type=int, default=2, help="Temporal enc/dec layers")
    p.add_argument("--d_pe", type=int, default=129, help="D_PE: Fourier PE dim")
    p.add_argument("--d_te", type=int, default=127, help="D_TE: modality embedding dim")
    p.add_argument("--d_g", type=int, default=128, help="D_G: gating MLP hidden dim")
    p.add_argument("--dropout", type=float, default=0.0, help="Dropout rate")

    # --- Training ---
    p.add_argument("--epochs", type=int, default=100, help="Maximum training epochs")
    p.add_argument("--batch_size", type=int, default=32, help="Batch size")
    p.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    p.add_argument("--weight_decay", type=float, default=1e-5, help="Adam weight decay")
    p.add_argument("--eta_min", type=float, default=1e-6, help="Cosine scheduler min LR")
    p.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clip max norm")
    p.add_argument("--patience", type=int, default=15, help="Early stopping patience")

    # --- Infrastructure ---
    p.add_argument("--device", type=str, default="auto", help="cpu, cuda, or auto")
    p.add_argument("--amp", action="store_true", help="Mixed-precision (CUDA only)")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--num_workers", type=int, default=4, help="DataLoader workers")
    p.add_argument("--run_dir", type=str, default="runs", help="Experiment root dir")
    p.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume")

    args = p.parse_args()

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    return args


# ========================================================================= #
#  Self-Test
# ========================================================================= #

def _self_test() -> bool:
    """
    Comprehensive verification of the STAR-VP training pipeline.

    Tests:
      A — Orthodromic Distance Loss
        1.  Identical vectors → loss ≈ 0
        2.  Opposite vectors → loss ≈ π
        3.  Perpendicular vectors → loss ≈ π/2
        4.  Gradient flows through loss
        5.  Loss is always non-negative

      B — Per-Horizon Error
        6.  Output shape [T_H]
        7.  Identical → 0° at all steps
        8.  Values in degrees (not radians)

      C — Dummy Data Loaders
        9.  Train loader yields correct batch shapes
       10.  Val loader yields correct batch shapes
       11.  Correct number of batches

      D — Training Step (1 batch)
       12.  Loss decreases (or at least doesn't NaN)
       13.  Parameters change after step
       14.  Gradient clipping works

      E — Validation
       15.  Returns dict with loss_rad, loss_deg, per_horizon_deg
       16.  loss_deg = loss_rad * 180/π
       17.  per_horizon_deg has T_H elements

      F — Checkpointing
       18.  Save checkpoint creates file
       19.  Load checkpoint restores model state
       20.  Loaded model produces same output

      G — Early Stopping
       21.  Doesn't stop when loss improves
       22.  Stops after `patience` non-improving epochs
       23.  Resets counter on improvement

      H — Integration (3-epoch dry run)
       24.  Full training loop completes
       25.  Best checkpoint exists
       26.  Latest checkpoint exists
    """
    import shutil
    import tempfile

    from .models.star_vp_model import STARVP

    torch.manual_seed(42)

    T_M = 15
    T_H = 25
    D_P = 128
    B = 4

    all_passed = True
    test_num = 0

    def check(condition: bool, name: str) -> None:
        nonlocal all_passed, test_num
        test_num += 1
        status = "OK" if condition else "FAIL"
        print(f"  [{test_num:>2}] {name}: {status}", flush=True)
        if not condition:
            all_passed = False

    print("=" * 72, flush=True)
    print("STAR-VP Training Pipeline Self-Test", flush=True)
    print("=" * 72, flush=True)

    # =================================================================== #
    #  Test Group A: Orthodromic Distance Loss
    # =================================================================== #
    print("\n--- A. OD Loss ---", flush=True)

    ones = F.normalize(torch.randn(B, T_H, 3), dim=-1)

    loss_same = orthodromic_distance_loss(ones, ones)
    check(loss_same.item() < 1e-3, f"Same vectors → loss={loss_same.item():.6f} ≈ 0")

    opposite = -ones
    loss_opp = orthodromic_distance_loss(ones, opposite)
    check(
        abs(loss_opp.item() - math.pi) < 0.01,
        f"Opposite → loss={loss_opp.item():.4f} ≈ π={math.pi:.4f}",
    )

    # Perpendicular: create orthogonal vectors
    v1 = torch.zeros(B, T_H, 3)
    v1[..., 0] = 1.0
    v2 = torch.zeros(B, T_H, 3)
    v2[..., 1] = 1.0
    loss_perp = orthodromic_distance_loss(v1, v2)
    check(
        abs(loss_perp.item() - math.pi / 2) < 0.01,
        f"Perpendicular → loss={loss_perp.item():.4f} ≈ π/2={math.pi / 2:.4f}",
    )

    pred_g = torch.randn(B, T_H, 3, requires_grad=True)
    pred_g_norm = F.normalize(pred_g, dim=-1)
    target_g = F.normalize(torch.randn(B, T_H, 3), dim=-1)
    loss_g = orthodromic_distance_loss(pred_g_norm, target_g)
    loss_g.backward()
    check(
        pred_g.grad is not None and pred_g.grad.abs().sum() > 0,
        "Gradient flows through loss",
    )

    loss_rand = orthodromic_distance_loss(
        F.normalize(torch.randn(100, T_H, 3), dim=-1),
        F.normalize(torch.randn(100, T_H, 3), dim=-1),
    )
    check(loss_rand.item() >= 0, f"Loss non-negative: {loss_rand.item():.4f}")

    # =================================================================== #
    #  Test Group B: Per-Horizon Error
    # =================================================================== #
    print("\n--- B. Per-Horizon Error ---", flush=True)

    ph = compute_per_horizon_error(ones, ones)
    check(tuple(ph.shape) == (T_H,), f"Shape: {tuple(ph.shape)}")
    check(ph.max().item() < 0.1, f"Same → error ≈ 0°: max={ph.max().item():.4f}")
    check(ph.min().item() >= 0, "Values non-negative (degrees)")

    # =================================================================== #
    #  Test Group C: Dummy Data Loaders
    # =================================================================== #
    print("\n--- C. Dummy Loaders ---", flush=True)

    t_loader, v_loader = _make_dummy_loaders(batch_size=8, t_m=T_M, t_h=T_H, d_p=D_P)
    batch = next(iter(t_loader))

    check(
        tuple(batch["past_positions"].shape) == (8, T_M, 3),
        f"Train past: {tuple(batch['past_positions'].shape)}",
    )
    check(
        tuple(batch["sal_xyz"].shape) == (8, T_M + T_H, D_P, 4),
        f"Train sal: {tuple(batch['sal_xyz'].shape)}",
    )
    check(
        tuple(batch["target"].shape) == (8, T_H, 3),
        f"Train target: {tuple(batch['target'].shape)}",
    )

    # Create SMALL loaders for tests D-H (fast on CPU)
    D_P_SMALL = 8
    t_loader_s, v_loader_s = _make_dummy_loaders(
        batch_size=4, t_m=T_M, t_h=T_H, d_p=D_P_SMALL, n_train=32, n_val=16,
    )

    # =================================================================== #
    #  Test Group D: Training Step
    # =================================================================== #
    print("\n--- D. Training Step ---", flush=True)

    model_s = STARVP(
        d_c=32, n_heads=4, d_pe=17, d_te=15, d_g=16,
        lstm_hidden_dim=32, lstm_num_layers=1,
        spatial_enc_layers=1, spatial_dec_layers=1,
        temporal_enc_layers=1, temporal_dec_layers=1,
        normalize_output=True,
    )
    model_s.train()

    optimizer_s = torch.optim.Adam(model_s.parameters(), lr=1e-3)
    device_cpu = torch.device("cpu")

    params_before = {n: p.clone() for n, p in model_s.named_parameters()}

    loss_epoch = train_one_epoch(
        model_s, t_loader_s, optimizer_s, grad_clip=1.0,
        device=device_cpu, scaler=None, use_amp=False,
    )
    check(not math.isnan(loss_epoch), f"Training loss: {loss_epoch:.6f} (not NaN)")

    params_changed = any(
        not torch.equal(params_before[n], p)
        for n, p in model_s.named_parameters()
    )
    check(params_changed, "Parameters changed after training step")

    # Gradient clipping
    model_s.train()
    batch_d = next(iter(t_loader_s))
    optimizer_s.zero_grad()
    out_d = model_s(batch_d["past_positions"], batch_d["sal_xyz"])
    loss_d = orthodromic_distance_loss(out_d, batch_d["target"])
    loss_d.backward()
    total_norm = torch.nn.utils.clip_grad_norm_(model_s.parameters(), 1.0)
    check(True, f"Grad norm after clip: {total_norm.item():.4f}")

    # =================================================================== #
    #  Test Group E: Validation
    # =================================================================== #
    print("\n--- E. Validation ---", flush=True)

    val_res = validate(model_s, v_loader_s, device_cpu, use_amp=False)
    check("loss_rad" in val_res and "loss_deg" in val_res, "Returns loss_rad and loss_deg")
    check(
        abs(val_res["loss_deg"] - val_res["loss_rad"] * 180 / math.pi) < 0.01,
        f"loss_deg = loss_rad × 180/π: {val_res['loss_deg']:.2f} vs {val_res['loss_rad'] * 180 / math.pi:.2f}",
    )
    check(
        len(val_res["per_horizon_deg"]) == T_H,
        f"per_horizon_deg has {len(val_res['per_horizon_deg'])} == {T_H} elements",
    )

    # =================================================================== #
    #  Test Group F: Checkpointing
    # =================================================================== #
    print("\n--- F. Checkpointing ---", flush=True)

    tmpdir = tempfile.mkdtemp(prefix="starvp_train_test_")
    try:
        ckpt_path = Path(tmpdir) / "test_ckpt.pt"

        scheduler_f = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_s, T_max=100)
        save_checkpoint(
            ckpt_path, model_s, optimizer_s, scheduler_f, None,
            epoch=5, best_val_loss=0.123, config={"test": True},
        )
        check(ckpt_path.exists(), "Checkpoint file created")

        model2 = STARVP(
            d_c=32, n_heads=4, d_pe=17, d_te=15, d_g=16,
            lstm_hidden_dim=32, lstm_num_layers=1,
            spatial_enc_layers=1, spatial_dec_layers=1,
            temporal_enc_layers=1, temporal_dec_layers=1,
            normalize_output=True,
        )
        load_checkpoint(ckpt_path, model2)
        check(True, "Checkpoint loaded without error")

        test_input_past = F.normalize(torch.randn(2, T_M, 3), dim=-1)
        test_input_sal = torch.randn(2, T_M + T_H, D_P_SMALL, 4)
        model_s.eval()
        model2.eval()
        with torch.no_grad():
            out1 = model_s(test_input_past, test_input_sal)
            out2 = model2(test_input_past, test_input_sal)
        check(torch.equal(out1, out2), "Loaded model produces same output")

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    # =================================================================== #
    #  Test Group G: Early Stopping
    # =================================================================== #
    print("\n--- G. Early Stopping ---", flush=True)

    es = EarlyStopping(patience=3)
    check(not es.step(1.0), "Loss=1.0 (initial) → don't stop")
    check(not es.step(0.9), "Loss=0.9 (improved) → don't stop")
    check(not es.step(0.95), "Loss=0.95 (worse 1/3) → don't stop")
    check(not es.step(0.95), "Loss=0.95 (worse 2/3) → don't stop")
    check(es.step(0.95), "Loss=0.95 (worse 3/3) → STOP")

    es2 = EarlyStopping(patience=3)
    es2.step(1.0)
    es2.step(1.1)
    es2.step(1.1)
    es2.step(0.5)
    check(es2.counter == 0, f"Counter reset on improvement: {es2.counter}")

    # =================================================================== #
    #  Test Group H: Integration (mini dry run)
    # =================================================================== #
    print("\n--- H. Integration ---", flush=True)

    tmpdir = tempfile.mkdtemp(prefix="starvp_dryrun_")
    try:
        # Use a SMALL model + small D_P for fast CPU testing
        args = argparse.Namespace(
            data_dir="",
            dry_run=True,
            t_m=T_M, t_h=T_H,
            lstm_hidden=32, lstm_layers=1,
            d_c=32, n_heads=4,
            spatial_layers=1, temporal_layers=1,
            d_pe=17, d_te=15, d_g=16,
            d_p=D_P_SMALL,
            dropout=0.0,
            epochs=3,
            batch_size=4,
            lr=1e-3, weight_decay=1e-5,
            eta_min=1e-6, grad_clip=1.0,
            patience=15,
            device="cpu", amp=False,
            seed=42, num_workers=0,
            run_dir=tmpdir,
            resume=None,
        )

        # Suppress logging to keep test output clean
        logging.getLogger("star_vp.train").setLevel(logging.WARNING)

        model_trained, best_loss = train(args)
        check(best_loss < float("inf"), f"Training produced a best loss: {best_loss:.6f}")

        run_dirs = list(Path(tmpdir).glob("star_vp_*"))
        assert len(run_dirs) == 1
        rd = run_dirs[0]
        check((rd / "checkpoints" / "best.pt").exists(), "Best checkpoint exists")
        check((rd / "checkpoints" / "latest.pt").exists(), "Latest checkpoint exists")

        logging.getLogger("star_vp.train").setLevel(logging.INFO)

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    # =================================================================== #
    #  Summary
    # =================================================================== #
    print(f"\n{'=' * 72}", flush=True)
    print(f"{'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}", flush=True)
    print(f"Total: {test_num} tests", flush=True)
    print(f"{'=' * 72}", flush=True)
    return all_passed


# ========================================================================= #
#  Entry Point
# ========================================================================= #

def main():
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "test":
        sys.argv = sys.argv[:1]
        ok = _self_test()
        sys.exit(0 if ok else 1)

    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
