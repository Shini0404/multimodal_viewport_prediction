"""
=============================================================================
MUSE-VP Training Script  (Stage 6)
=============================================================================

Full training loop with geodesic loss, validation, checkpointing,
TensorBoard logging, early stopping, and ablation-row selection.

Usage
─────
  # Full MUSE-VP (ablation row 8) — when dataset is ready
  python -m muse_vp.train --ablation 8 --data_dir processed_data/

  # STAR-VP baseline (row 2)
  python -m muse_vp.train --ablation 2 --data_dir processed_data/

  # Dry run with dummy data (verifies the full pipeline, no dataset needed)
  python -m muse_vp.train --dry_run --ablation 8 --epochs 5

  # Resume from checkpoint
  python -m muse_vp.train --ablation 8 --data_dir processed_data/ --resume runs/exp01/checkpoints/latest.pt

  # GPU with mixed precision
  python -m muse_vp.train --ablation 8 --data_dir processed_data/ --device cuda --amp

Training configuration (from MUSE_VP_FINAL_ARCHITECTURE.md):

    Optimizer:      Adam (lr=1e-4, weight_decay=1e-5)
    Scheduler:      CosineAnnealingLR (T_max=max_epochs, eta_min=1e-6)
    Batch size:     32
    Max epochs:     100
    Early stopping: patience=10
    Gradient clip:  max_norm=1.0

Expected DataLoader batch format (dict of tensors):

    head_3d    [B, T_M, 3]       past head direction (unit vectors)
    eye_3d     [B, T_M, 3]       past eye gaze
    offset     [B, T_M, 3]       normalized eye-head offset
    fixation   [B, T_M, 2]       fixation features
    s_xyz      [B, T_H, K, 3]    saliency 3-D coordinates
    s_weight   [B, T_H, K]       saliency weights
    e_gaze_3d  [B, T_H, 3]       future eye gaze (gt for training)
    face_raw   [B, 5]            face expression features
    user_id    [B]               integer user IDs
    target     [B, T_H, 3]       ground-truth future head positions
=============================================================================
"""

import argparse
import json
import logging
import math
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

from muse_vp.models import (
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

logger = logging.getLogger("muse_vp.train")

# ========================================================================= #
#  Ablation row → factory mapping
# ========================================================================= #

ABLATION_FACTORIES = {
    1: ("LSTM-only",       create_lstm_only),
    2: ("STAR-VP",         create_star_vp),
    3: ("+Eye LSTM",       create_plus_eye_lstm),
    4: ("+Offset",         create_plus_offset),
    5: ("+Eye Spatial",    create_plus_eye_spatial),
    6: ("+Face",           create_plus_face),
    7: ("+User",           create_plus_user),
    8: ("Full MUSE-VP",    create_full_muse_vp),
}


# ========================================================================= #
#  Batch → model forward helper
# ========================================================================= #

def _batch_to_device(batch: dict, device: torch.device) -> dict:
    """Move all tensors in the batch dict to the target device."""
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()}


def _model_forward(model: MUSEVP, batch: dict) -> torch.Tensor:
    """Call model.forward() with the correct subset of batch keys."""
    return model(
        head_3d=batch["head_3d"],
        eye_3d=batch.get("eye_3d"),
        offset=batch.get("offset"),
        fixation=batch.get("fixation"),
        s_xyz=batch.get("s_xyz"),
        s_weight=batch.get("s_weight"),
        e_gaze_3d=batch.get("e_gaze_3d"),
        face_raw=batch.get("face_raw"),
        user_id=batch.get("user_id"),
    )


# ========================================================================= #
#  Per-horizon evaluation
# ========================================================================= #

@torch.no_grad()
def compute_per_horizon_error(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """
    Geodesic error at each prediction timestep (in degrees).

    Args:
        pred:   [B, T_H, 3] unit vectors
        target: [B, T_H, 3] unit vectors

    Returns:
        [T_H] tensor — mean angular error (degrees) at each horizon step.
    """
    cos_sim = (pred * target).sum(dim=-1).clamp(-1 + 1e-7, 1 - 1e-7)
    angular_err_rad = torch.acos(cos_sim)
    return angular_err_rad.mean(dim=0) * (180.0 / math.pi)


# ========================================================================= #
#  Training epoch
# ========================================================================= #

def train_one_epoch(
    model: MUSEVP,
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
        batch = _batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            p_hat = _model_forward(model, batch)
            loss = geodesic_loss(p_hat, batch["target"])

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
#  Validation epoch
# ========================================================================= #

@torch.no_grad()
def validate(
    model: MUSEVP,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> dict:
    """
    Run validation.  Returns dict with:
        loss_rad   — mean geodesic loss (radians)
        loss_deg   — mean geodesic loss (degrees)
        per_horizon_deg — [T_H] tensor, error at each horizon step
    """
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_per_horizon = []

    for batch in loader:
        batch = _batch_to_device(batch, device)

        with torch.amp.autocast("cuda", enabled=use_amp):
            p_hat = _model_forward(model, batch)
            loss = geodesic_loss(p_hat, batch["target"])

        total_loss += loss.item()
        all_per_horizon.append(compute_per_horizon_error(p_hat, batch["target"]))
        n_batches += 1

    mean_loss = total_loss / max(n_batches, 1)
    per_horizon = torch.stack(all_per_horizon).mean(dim=0) if all_per_horizon else torch.zeros(1)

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
    model: MUSEVP,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler | None,
    epoch: int,
    best_val_loss: float,
    args: argparse.Namespace,
):
    state = {
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "args": vars(args),
    }
    if scaler is not None:
        state["scaler_state_dict"] = scaler.state_dict()
    torch.save(state, path)


def load_checkpoint(
    path: Path,
    model: MUSEVP,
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
#  Early stopping
# ========================================================================= #

class EarlyStopping:
    """Stop training when validation loss hasn't improved for `patience` epochs."""

    def __init__(self, patience: int = 10):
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
#  Dummy data loaders (for --dry_run)
# ========================================================================= #

def _make_dummy_loaders(
    batch_size: int,
    T_M: int,
    T_H: int,
    K: int,
    num_users: int,
    n_train: int = 256,
    n_val: int = 64,
) -> tuple[DataLoader, DataLoader]:
    """Create small dummy DataLoaders for pipeline verification."""

    def _make_dataset(n: int) -> DataLoader:
        data = {
            "head_3d":   F.normalize(torch.randn(n, T_M, 3), dim=-1),
            "eye_3d":    F.normalize(torch.randn(n, T_M, 3), dim=-1),
            "offset":    torch.randn(n, T_M, 3) * 0.3,
            "fixation":  torch.cat([
                (torch.rand(n, T_M, 1) > 0.4).float(),
                torch.rand(n, T_M, 1),
            ], dim=-1),
            "s_xyz":     F.normalize(torch.randn(n, T_H, K, 3), dim=-1),
            "s_weight":  torch.softmax(torch.randn(n, T_H, K), dim=-1),
            "e_gaze_3d": F.normalize(torch.randn(n, T_H, 3), dim=-1),
            "face_raw":  torch.rand(n, 5),
            "user_id":   torch.randint(0, num_users, (n,)),
            "target":    F.normalize(torch.randn(n, T_H, 3), dim=-1),
        }
        return data

    class _DictDataset(torch.utils.data.Dataset):
        def __init__(self, data_dict):
            self._data = data_dict
            self._len = len(next(iter(data_dict.values())))

        def __len__(self):
            return self._len

        def __getitem__(self, idx):
            return {k: v[idx] for k, v in self._data.items()}

    train_ds = _DictDataset(_make_dataset(n_train))
    val_ds = _DictDataset(_make_dataset(n_val))

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
    )
    return train_loader, val_loader


# ========================================================================= #
#  Main training function
# ========================================================================= #

def train(args: argparse.Namespace):
    """Full training procedure."""

    # ----- Setup -----
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    use_amp = args.amp and device.type == "cuda"

    # ----- Run directory -----
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ablation_name, factory = ABLATION_FACTORIES[args.ablation]
    run_name = f"row{args.ablation}_{ablation_name.replace(' ', '_').replace('+', 'plus')}_{timestamp}"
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
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))

    logger.info("=" * 60)
    logger.info(f"MUSE-VP Training — Ablation Row {args.ablation}: {ablation_name}")
    logger.info(f"Run directory: {run_dir}")
    logger.info(f"Device: {device}  |  AMP: {use_amp}")
    logger.info("=" * 60)

    # Save args
    with open(run_dir / "args.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    # ----- Model -----
    model_kwargs = dict(
        T_M=args.T_M, T_H=args.T_H, K=args.K,
        hidden_dim=args.hidden_dim,
        num_users=args.num_users,
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        d_f=args.d_f,
        gating_hidden=args.gating_hidden,
        dropout=args.dropout,
    )
    model = factory(**model_kwargs).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {n_params:,}")
    logger.info(f"Model config: {model.extra_repr()}")

    # ----- Data -----
    if args.dry_run:
        logger.info("DRY RUN — using dummy data")
        train_loader, val_loader = _make_dummy_loaders(
            args.batch_size, args.T_M, args.T_H, args.K, args.num_users,
        )
    else:
        # Import dataset when available
        try:
            from muse_vp.dataset import create_dataloaders
            train_loader, val_loader = create_dataloaders(
                data_dir=args.data_dir,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                T_M=args.T_M,
                T_H=args.T_H,
            )
        except ImportError:
            logger.error(
                "muse_vp.dataset not found. Use --dry_run for testing, "
                "or implement muse_vp/dataset.py first."
            )
            raise

    logger.info(f"Train batches: {len(train_loader)}  |  Val batches: {len(val_loader)}")

    # ----- Optimizer, scheduler, scaler -----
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

    # ----- Training loop -----
    logger.info(f"Starting training for {args.epochs} epochs "
                f"(from epoch {start_epoch})")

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

        # Step scheduler
        scheduler.step()

        elapsed = time.perf_counter() - t0

        # ----- Logging -----
        logger.info(
            f"Epoch {epoch:>3d}/{args.epochs} | "
            f"train={train_loss:.6f} rad | "
            f"val={val_loss:.6f} rad ({val_deg:.2f}°) | "
            f"lr={lr:.2e} | "
            f"{elapsed:.1f}s"
        )

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val_rad", val_loss, epoch)
        writer.add_scalar("Loss/val_deg", val_deg, epoch)
        writer.add_scalar("LR", lr, epoch)

        T_H = len(per_horizon)
        fps = 5
        for t_idx in range(T_H):
            sec = (t_idx + 1) / fps
            writer.add_scalar(f"PerHorizon/{sec:.1f}s", per_horizon[t_idx].item(), epoch)

        if T_H >= 5:
            horizons_1s = per_horizon[fps - 1].item()
            horizons_3s = per_horizon[3 * fps - 1].item() if T_H >= 3 * fps else float("nan")
            horizons_5s = per_horizon[-1].item()
            logger.info(
                f"         per-horizon: "
                f"1s={horizons_1s:.2f}° | "
                f"3s={horizons_3s:.2f}° | "
                f"5s={horizons_5s:.2f}°"
            )

        # ----- Checkpointing -----
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            save_checkpoint(
                ckpt_dir / "best.pt",
                model, optimizer, scheduler, scaler,
                epoch, best_val_loss, args,
            )
            logger.info(f"         ★ New best model saved (val={val_deg:.2f}°)")

        save_checkpoint(
            ckpt_dir / "latest.pt",
            model, optimizer, scheduler, scaler,
            epoch, best_val_loss, args,
        )

        # ----- Early stopping -----
        if early_stopping.step(val_loss):
            logger.info(
                f"Early stopping at epoch {epoch} "
                f"(no improvement for {args.patience} epochs)"
            )
            break

    # ----- Final summary -----
    writer.close()

    logger.info("=" * 60)
    logger.info(f"Training complete.")
    logger.info(f"Best validation loss: {best_val_loss:.6f} rad "
                f"({best_val_loss * 180 / math.pi:.2f}°)")
    logger.info(f"Best checkpoint: {ckpt_dir / 'best.pt'}")
    logger.info(f"TensorBoard logs: {run_dir / 'tb'}")
    logger.info("=" * 60)

    return model, best_val_loss


# ========================================================================= #
#  CLI
# ========================================================================= #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="MUSE-VP Training Script",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- Ablation ---
    p.add_argument("--ablation", type=int, default=8, choices=range(1, 9),
                   help="Ablation row (1=LSTM-only … 8=Full MUSE-VP)")

    # --- Data ---
    p.add_argument("--data_dir", type=str, default="processed_data",
                   help="Path to preprocessed .pt files")
    p.add_argument("--dry_run", action="store_true",
                   help="Use dummy data (no dataset needed)")

    # --- Architecture hyperparameters ---
    p.add_argument("--T_M", type=int, default=25,
                   help="Past observation window (frames)")
    p.add_argument("--T_H", type=int, default=25,
                   help="Future prediction horizon (frames)")
    p.add_argument("--K", type=int, default=32,
                   help="Top-K saliency points")
    p.add_argument("--hidden_dim", type=int, default=128,
                   help="LSTM hidden dimension")
    p.add_argument("--num_users", type=int, default=24,
                   help="Number of users in embedding table")
    p.add_argument("--d_model", type=int, default=64,
                   help="Attention model dimension")
    p.add_argument("--n_heads", type=int, default=4,
                   help="Attention heads")
    p.add_argument("--d_ff", type=int, default=256,
                   help="Attention FFN dimension")
    p.add_argument("--d_f", type=int, default=16,
                   help="Face embedding dimension")
    p.add_argument("--gating_hidden", type=int, default=128,
                   help="Gating MLP hidden dimension")
    p.add_argument("--dropout", type=float, default=0.1,
                   help="Dropout rate for attention modules")

    # --- Training hyperparameters ---
    p.add_argument("--epochs", type=int, default=100,
                   help="Maximum training epochs")
    p.add_argument("--batch_size", type=int, default=32,
                   help="Batch size")
    p.add_argument("--lr", type=float, default=1e-4,
                   help="Learning rate")
    p.add_argument("--weight_decay", type=float, default=1e-5,
                   help="Adam weight decay")
    p.add_argument("--eta_min", type=float, default=1e-6,
                   help="CosineAnnealingLR minimum learning rate")
    p.add_argument("--grad_clip", type=float, default=1.0,
                   help="Gradient clipping max norm")
    p.add_argument("--patience", type=int, default=10,
                   help="Early stopping patience (epochs)")

    # --- Infrastructure ---
    p.add_argument("--device", type=str, default="auto",
                   help="Device: cpu, cuda, or auto")
    p.add_argument("--amp", action="store_true",
                   help="Enable mixed-precision training (CUDA only)")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed for reproducibility")
    p.add_argument("--num_workers", type=int, default=4,
                   help="DataLoader worker processes")
    p.add_argument("--run_dir", type=str, default="runs",
                   help="Root directory for experiment runs")
    p.add_argument("--resume", type=str, default=None,
                   help="Path to checkpoint to resume from")

    args = p.parse_args()

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    return args


def main():
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
