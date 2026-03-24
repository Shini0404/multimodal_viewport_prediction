"""
=============================================================================
STAR-VP Evaluation Script
=============================================================================

Paper:  Section 4.1.3 (Performance Metrics), Equations 10–11
        Section 4.2 (Results and Analysis)

Evaluates a trained STAR-VP model using the paper's two metrics:

    Metric 1 — Orthodromic Distance (OD)        (Eq. 10, lower is better)
        OD(P1, P2) = arccos(P1 · P2)
        Reported per prediction step (0.2s … 5.0s), averaged over
        short-term (<1s), long-term (2–5s), and overall.

    Metric 2 — Intersection over Union (IoU)     (Eq. 11, higher is better)
        Divide ERP frame into 9 × 16 = 144 tiles.
        FOV = 100° ⇒ half-angle = 50°.
        Tile is "in viewport" if angle(tile_center, viewpoint) < 50°.
        IoU = |tiles in both predicted AND actual| / |tiles in predicted OR actual|
        Reported per prediction step and averaged over long-term (2–5s).

Usage
─────
  # Evaluate on test split (from preprocessed data)
  python -m star_vp.evaluate --checkpoint runs/star_vp_*/checkpoints/best.pt \\
                             --data_dir star_vp/processed_data

  # Evaluate on a specific device
  python -m star_vp.evaluate --checkpoint best.pt --data_dir data/ --device cuda

  # Dry run (synthetic data, verifies pipeline)
  python -m star_vp.evaluate --dry_run

  # Self-test
  python -m star_vp.evaluate test

Tile Coordinate Convention
──────────────────────────
  Uses the SAME physics spherical convention as SalMapProcessor (Eq. 1):
      Row i ∈ [0, N_rows):  φ = π · (i + 0.5) / N_rows      (polar, 0=N.pole)
      Col j ∈ [0, N_cols):  θ = 2π · (j + 0.5) / N_cols     (azimuthal)
      x = cos(θ) · sin(φ)
      y = sin(θ) · sin(φ)
      z = cos(φ)
=============================================================================
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger("star_vp.evaluate")

FPS = 5


# ========================================================================= #
#  Tile Centers on the Unit Sphere  (Paper Sec 4.1.3)
# ========================================================================= #

def compute_tile_centers(
    n_rows: int = 9,
    n_cols: int = 16,
) -> torch.Tensor:
    """
    Compute 3D unit-sphere coordinates for the center of each ERP tile.

    ERP grid: n_rows × n_cols tiles.
    Convention matches paper's Eq. 1 (physics spherical):
        Row i → polar angle  φ = π · (i + 0.5) / n_rows
        Col j → azimuth      θ = 2π · (j + 0.5) / n_cols
        x = cos(θ) · sin(φ),  y = sin(θ) · sin(φ),  z = cos(φ)

    Returns:
        [n_rows * n_cols, 3] — unit vectors for each tile center.
    """
    row_idx = torch.arange(n_rows, dtype=torch.float32)
    col_idx = torch.arange(n_cols, dtype=torch.float32)

    phi = math.pi * (row_idx + 0.5) / n_rows       # [n_rows] polar
    theta = 2.0 * math.pi * (col_idx + 0.5) / n_cols  # [n_cols] azimuth

    phi_grid = phi.unsqueeze(1).expand(n_rows, n_cols)     # [R, C]
    theta_grid = theta.unsqueeze(0).expand(n_rows, n_cols) # [R, C]

    sin_phi = torch.sin(phi_grid)
    cos_phi = torch.cos(phi_grid)
    sin_theta = torch.sin(theta_grid)
    cos_theta = torch.cos(theta_grid)

    x = cos_theta * sin_phi   # [R, C]
    y = sin_theta * sin_phi   # [R, C]
    z = cos_phi               # [R, C]

    centers = torch.stack([x, y, z], dim=-1)  # [R, C, 3]
    return centers.reshape(-1, 3)             # [R*C, 3]


# Pre-compute at module load (no learnable parameters, constant)
_TILE_CENTERS_9x16: torch.Tensor | None = None


def _get_tile_centers(device: torch.device) -> torch.Tensor:
    """Lazily compute and cache tile centers on the requested device."""
    global _TILE_CENTERS_9x16
    if _TILE_CENTERS_9x16 is None:
        _TILE_CENTERS_9x16 = compute_tile_centers(9, 16)
    return _TILE_CENTERS_9x16.to(device)


# ========================================================================= #
#  Orthodromic Distance (OD)  —  Paper Eq. 10
# ========================================================================= #

@torch.no_grad()
def compute_od_per_step(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """
    Per-timestep Orthodromic Distance (radians).

    Args:
        pred:   [B, T_H, 3] predicted unit vectors.
        target: [B, T_H, 3] ground-truth unit vectors.

    Returns:
        [B, T_H] — OD in radians at each prediction step per sample.
    """
    cos_sim = (pred * target).sum(dim=-1)              # [B, T_H]
    cos_sim = cos_sim.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    return torch.acos(cos_sim)                         # [B, T_H]


# ========================================================================= #
#  Intersection over Union (IoU)  —  Paper Eq. 11
# ========================================================================= #

@torch.no_grad()
def compute_iou_per_step(
    pred: torch.Tensor,
    target: torch.Tensor,
    fov_half_deg: float = 50.0,
    n_rows: int = 9,
    n_cols: int = 16,
) -> torch.Tensor:
    """
    Per-timestep Intersection over Union.

    For each timestep and sample:
      1. Compute angle between each tile center and the viewpoint.
      2. Tile is "in viewport" if angle < fov_half_deg.
      3. IoU = |intersection| / max(|union|, 1).

    Args:
        pred:         [B, T_H, 3] predicted unit vectors.
        target:       [B, T_H, 3] ground-truth unit vectors.
        fov_half_deg: Half of the field of view in degrees (paper: 50°).
        n_rows:       Tile grid rows (paper: 9).
        n_cols:       Tile grid columns (paper: 16).

    Returns:
        [B, T_H] — IoU at each prediction step per sample.
    """
    B, T_H, _ = pred.shape
    device = pred.device

    tile_centers = _get_tile_centers(device)       # [N_tiles, 3]
    N_tiles = tile_centers.shape[0]
    fov_half_rad = fov_half_deg * (math.pi / 180.0)

    # Compute angles: tile_centers [N, 3]  vs  viewpoints [B, T_H, 3]
    # Broadcast: tile_centers → [1, 1, N, 3],  viewpoints → [B, T_H, 1, 3]
    tc = tile_centers.unsqueeze(0).unsqueeze(0)    # [1, 1, N, 3]

    pred_expanded = pred.unsqueeze(2)              # [B, T_H, 1, 3]
    target_expanded = target.unsqueeze(2)          # [B, T_H, 1, 3]

    # Dot products → angles
    cos_pred = (tc * pred_expanded).sum(dim=-1)    # [B, T_H, N]
    cos_pred = cos_pred.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    angle_pred = torch.acos(cos_pred)              # [B, T_H, N]

    cos_tgt = (tc * target_expanded).sum(dim=-1)   # [B, T_H, N]
    cos_tgt = cos_tgt.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    angle_tgt = torch.acos(cos_tgt)               # [B, T_H, N]

    # Tile visibility masks
    pred_in_view = angle_pred < fov_half_rad       # [B, T_H, N] bool
    tgt_in_view = angle_tgt < fov_half_rad         # [B, T_H, N] bool

    # IoU per sample per timestep
    intersection = (pred_in_view & tgt_in_view).float().sum(dim=-1)  # [B, T_H]
    union = (pred_in_view | tgt_in_view).float().sum(dim=-1)         # [B, T_H]

    iou = intersection / union.clamp(min=1.0)      # [B, T_H]
    return iou


# ========================================================================= #
#  Aggregate Metrics
# ========================================================================= #

def aggregate_results(
    od_per_step: torch.Tensor,
    iou_per_step: torch.Tensor,
    fps: int = FPS,
) -> dict:
    """
    Aggregate per-step metrics into the reporting format used in the paper.

    Paper reports:
        - Per-step values at 0.2s, 0.4s, … 5.0s (25 steps at 5fps)
        - Short-term average (<1s): steps 1–4 (0.2s–0.8s)
        - Long-term average (2–5s): steps 10–25 (2.0s–5.0s)
        - Overall average (all steps)

    Args:
        od_per_step:  [T_H] mean OD (radians) at each step.
        iou_per_step: [T_H] mean IoU (fraction) at each step.
        fps:          Sampling rate (default 5).

    Returns:
        Dict with detailed results.
    """
    T_H = od_per_step.shape[0]

    # Per-step breakdown
    time_labels = [(t + 1) / fps for t in range(T_H)]

    od_list = od_per_step.tolist()
    iou_list = iou_per_step.tolist()

    # Index ranges (0-based):
    #   Step index i → time = (i+1) / fps seconds.
    #   Short-term (<1s):  0.2, 0.4, 0.6, 0.8s → indices 0,1,2,3
    #   Long-term (2–5s):  2.0, 2.2, … 5.0s    → indices 9,10,…,24
    short_end = min(fps - 2, T_H - 1)               # fps-2 = 3 for 5fps
    long_start = 2 * fps - 1                         # 9 for 5fps

    short_indices = list(range(0, short_end + 1))    # [0,1,2,3]
    long_indices = list(range(long_start, T_H))      # [9,10,...,24]

    od_short = od_per_step[short_indices].mean().item() if short_indices else float("nan")
    od_long = od_per_step[long_indices].mean().item() if long_indices else float("nan")
    od_overall = od_per_step.mean().item()

    iou_short = iou_per_step[short_indices].mean().item() if short_indices else float("nan")
    iou_long = iou_per_step[long_indices].mean().item() if long_indices else float("nan")
    iou_overall = iou_per_step.mean().item()

    return {
        "fps": fps,
        "T_H": T_H,
        "time_labels": time_labels,
        "od_per_step": od_list,
        "iou_per_step": iou_list,
        "od_short_term": od_short,
        "od_long_term": od_long,
        "od_overall": od_overall,
        "iou_short_term": iou_short,
        "iou_long_term": iou_long,
        "iou_overall": iou_overall,
    }


# ========================================================================= #
#  Pretty-print Results
# ========================================================================= #

def print_results(results: dict) -> None:
    """Print evaluation results in a readable table format."""
    T_H = results["T_H"]
    time_labels = results["time_labels"]
    od = results["od_per_step"]
    iou = results["iou_per_step"]

    print("=" * 80)
    print("STAR-VP Evaluation Results")
    print("=" * 80)

    # Per-step table
    print(f"\n{'Step':>6s} {'Time(s)':>8s} {'OD (rad)':>10s} {'OD (deg)':>10s} {'IoU (%)':>10s}")
    print("-" * 48)
    for t in range(T_H):
        od_deg = od[t] * (180.0 / math.pi)
        print(f"{t + 1:>6d} {time_labels[t]:>8.1f} {od[t]:>10.4f} {od_deg:>10.2f} {iou[t] * 100:>10.2f}")

    # Summary
    print("\n" + "-" * 48)
    print(f"{'Short-term (<1s)':>24s}: OD={results['od_short_term']:.4f} rad "
          f"({results['od_short_term'] * 180 / math.pi:.2f}\u00b0), "
          f"IoU={results['iou_short_term'] * 100:.2f}%")
    print(f"{'Long-term (2-5s)':>24s}: OD={results['od_long_term']:.4f} rad "
          f"({results['od_long_term'] * 180 / math.pi:.2f}\u00b0), "
          f"IoU={results['iou_long_term'] * 100:.2f}%")
    print(f"{'Overall':>24s}: OD={results['od_overall']:.4f} rad "
          f"({results['od_overall'] * 180 / math.pi:.2f}\u00b0), "
          f"IoU={results['iou_overall'] * 100:.2f}%")
    print("=" * 80)


# ========================================================================= #
#  Evaluation Loop
# ========================================================================= #

@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict:
    """
    Full evaluation of a STAR-VP model on a DataLoader.

    Computes per-sample per-step OD and IoU, then aggregates.

    Args:
        model:  STAR-VP model (already on device).
        loader: DataLoader yielding {past_positions, sal_xyz, target}.
        device: torch device.

    Returns:
        Dict of aggregated results (see aggregate_results).
    """
    model.eval()

    all_od: list[torch.Tensor] = []
    all_iou: list[torch.Tensor] = []

    for batch in loader:
        past = batch["past_positions"].to(device)
        sal = batch["sal_xyz"].to(device)
        target = batch["target"].to(device)

        p_hat = model(past, sal)                       # [B, T_H, 3]

        od_batch = compute_od_per_step(p_hat, target)  # [B, T_H]
        iou_batch = compute_iou_per_step(p_hat, target)  # [B, T_H]

        all_od.append(od_batch)
        all_iou.append(iou_batch)

    # Concatenate all samples → [N_total, T_H], then mean over samples
    od_all = torch.cat(all_od, dim=0)                  # [N, T_H]
    iou_all = torch.cat(all_iou, dim=0)                # [N, T_H]

    od_mean = od_all.mean(dim=0)                       # [T_H]
    iou_mean = iou_all.mean(dim=0)                     # [T_H]

    return aggregate_results(od_mean, iou_mean)


# ========================================================================= #
#  Dummy Data for --dry_run
# ========================================================================= #

def _make_dummy_loader(
    batch_size: int = 8,
    t_m: int = 15,
    t_h: int = 25,
    d_p: int = 128,
    n_samples: int = 64,
) -> DataLoader:
    """Synthetic DataLoader for pipeline verification."""

    class _DictDataset(Dataset):
        def __init__(self, n: int):
            self._n = n
            self._past = F.normalize(torch.randn(n, t_m, 3), dim=-1)
            self._sal = torch.randn(n, t_m + t_h, d_p, 4)
            self._target = F.normalize(torch.randn(n, t_h, 3), dim=-1)

        def __len__(self) -> int:
            return self._n

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            return {
                "past_positions": self._past[idx],
                "sal_xyz": self._sal[idx],
                "target": self._target[idx],
            }

    return DataLoader(_DictDataset(n_samples), batch_size=batch_size, shuffle=False)


# ========================================================================= #
#  Main Evaluation Entry Point
# ========================================================================= #

def run_evaluation(args: argparse.Namespace) -> dict:
    """Load model, run evaluation, print and save results."""
    from .models.star_vp_model import STARVP

    device = torch.device(args.device)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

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
        dropout=0.0,
        normalize_output=True,
    ).to(device)

    # ----- Load Checkpoint -----
    if args.checkpoint:
        logger.info("Loading checkpoint: %s", args.checkpoint)
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        ckpt_epoch = ckpt.get("epoch", "?")
        ckpt_best = ckpt.get("best_val_loss", "?")
        logger.info("Loaded epoch %s, best_val_loss=%s", ckpt_epoch, ckpt_best)
    else:
        logger.warning("No checkpoint specified — evaluating with random weights.")

    n_params = sum(p.numel() for p in model.parameters())
    logger.info("Model parameters: %s", f"{n_params:,}")

    # ----- Data -----
    if args.dry_run:
        logger.info("DRY RUN — using synthetic data")
        test_loader = _make_dummy_loader(
            batch_size=args.batch_size, t_m=args.t_m, t_h=args.t_h,
            d_p=getattr(args, "d_p", 128),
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
        test_loader = loaders["test"]

    logger.info("Test batches: %d", len(test_loader))

    # ----- Evaluate -----
    results = evaluate(model, test_loader, device)

    # ----- Print -----
    print_results(results)

    # ----- Save -----
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info("Results saved to %s", out_path)

    return results


# ========================================================================= #
#  CLI
# ========================================================================= #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="STAR-VP Evaluation Script",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    p.add_argument("--checkpoint", type=str, default=None,
                    help="Path to model checkpoint (.pt)")
    p.add_argument("--data_dir", type=str, default="star_vp/processed_data",
                    help="Path to preprocessed data directory")
    p.add_argument("--output", type=str, default=None,
                    help="Path to save results JSON")
    p.add_argument("--dry_run", action="store_true",
                    help="Use synthetic data (no dataset needed)")

    # Architecture (Table 1 defaults — must match training)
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

    # Infrastructure
    p.add_argument("--batch_size", type=int, default=64, help="Batch size for eval")
    p.add_argument("--device", type=str, default="auto", help="cpu, cuda, or auto")
    p.add_argument("--num_workers", type=int, default=4, help="DataLoader workers")

    args = p.parse_args()

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    return args


# ========================================================================= #
#  Self-Test
# ========================================================================= #

def _self_test() -> bool:
    """
    Comprehensive verification of the STAR-VP evaluation pipeline.

    Tests:
      A — Tile Centers
        1.  Shape is [144, 3]
        2.  All unit vectors (norm ≈ 1)
        3.  Top-center tile → near north pole (z ≈ 1)
        4.  Bottom-center tile → near south pole (z ≈ -1)
        5.  Equator row tiles have z ≈ 0

      B — Orthodromic Distance
        6.  Same points → OD ≈ 0 at all steps
        7.  Opposite points → OD ≈ π
        8.  Perpendicular → OD ≈ π/2
        9.  Output shape [B, T_H]

      C — IoU
       10.  Same viewpoint → IoU = 1.0 at all steps
       11.  Opposite viewpoints → IoU = 0.0
       12.  Output shape [B, T_H]
       13.  IoU values in [0, 1]

      D — Aggregate Results
       14.  Returns all expected keys
       15.  Short-term uses steps 0–3 (0.2s–0.8s)
       16.  Long-term uses steps 9–24 (2.0s–5.0s)
       17.  Overall is mean of all 25 steps

      E — Integration (dry-run evaluation)
       18.  evaluate() returns a dict with per-step OD/IoU
       19.  Per-step lists have T_H elements
       20.  OD values are positive
       21.  IoU values in [0, 1]
       22.  Pretty-print runs without error
    """
    from .models.star_vp_model import STARVP

    torch.manual_seed(42)

    T_M = 15
    T_H = 25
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
    print("STAR-VP Evaluation Pipeline Self-Test", flush=True)
    print("=" * 72, flush=True)

    # =================================================================== #
    #  A. Tile Centers
    # =================================================================== #
    print("\n--- A. Tile Centers ---", flush=True)

    tc = compute_tile_centers(9, 16)
    check(tuple(tc.shape) == (144, 3), f"Shape: {tuple(tc.shape)}")

    norms = tc.norm(dim=-1)
    check(
        (norms - 1.0).abs().max().item() < 1e-6,
        f"All unit vectors: max|norm-1|={( norms - 1.0).abs().max().item():.2e}",
    )

    # Row 0 (top) should be near north pole (z close to 1)
    # Row 0: φ = π * 0.5 / 9 ≈ 0.1745 rad → z = cos(0.1745) ≈ 0.985
    top_row = tc[:16]
    check(
        top_row[:, 2].mean().item() > 0.9,
        f"Top row z-mean: {top_row[:, 2].mean().item():.4f} > 0.9",
    )

    # Row 8 (bottom) → φ = π * 8.5 / 9 ≈ 2.967 → z = cos(2.967) ≈ -0.985
    bottom_row = tc[8 * 16 : 9 * 16]
    check(
        bottom_row[:, 2].mean().item() < -0.9,
        f"Bottom row z-mean: {bottom_row[:, 2].mean().item():.4f} < -0.9",
    )

    # Equator row (row 4): φ = π * 4.5 / 9 = π/2 → z = cos(π/2) = 0
    equator_row = tc[4 * 16 : 5 * 16]
    check(
        equator_row[:, 2].abs().max().item() < 0.2,
        f"Equator row z-range: {equator_row[:, 2].abs().max().item():.4f} < 0.2",
    )

    # =================================================================== #
    #  B. Orthodromic Distance
    # =================================================================== #
    print("\n--- B. Orthodromic Distance ---", flush=True)

    v1 = F.normalize(torch.randn(B, T_H, 3), dim=-1)

    od_same = compute_od_per_step(v1, v1)
    check(od_same.max().item() < 1e-3, f"Same → OD max={od_same.max().item():.6f} ≈ 0")

    od_opp = compute_od_per_step(v1, -v1)
    check(
        (od_opp - math.pi).abs().max().item() < 0.01,
        f"Opposite → OD max_err={( od_opp - math.pi).abs().max().item():.6f} ≈ 0",
    )

    x_axis = torch.zeros(B, T_H, 3); x_axis[..., 0] = 1.0
    y_axis = torch.zeros(B, T_H, 3); y_axis[..., 1] = 1.0
    od_perp = compute_od_per_step(x_axis, y_axis)
    check(
        (od_perp - math.pi / 2).abs().max().item() < 0.01,
        f"Perpendicular → OD ≈ π/2, err={( od_perp - math.pi / 2).abs().max().item():.6f}",
    )

    check(tuple(od_same.shape) == (B, T_H), f"Shape: {tuple(od_same.shape)}")

    # =================================================================== #
    #  C. IoU
    # =================================================================== #
    print("\n--- C. IoU ---", flush=True)

    iou_same = compute_iou_per_step(v1, v1)
    check(
        (iou_same - 1.0).abs().max().item() < 1e-5,
        f"Same → IoU={iou_same.min().item():.6f} ≈ 1.0",
    )

    iou_opp = compute_iou_per_step(v1, -v1)
    check(
        iou_opp.max().item() < 0.01,
        f"Opposite → IoU max={iou_opp.max().item():.6f} ≈ 0.0",
    )

    check(tuple(iou_same.shape) == (B, T_H), f"Shape: {tuple(iou_same.shape)}")

    rand_pred = F.normalize(torch.randn(B, T_H, 3), dim=-1)
    rand_tgt = F.normalize(torch.randn(B, T_H, 3), dim=-1)
    iou_rand = compute_iou_per_step(rand_pred, rand_tgt)
    check(
        iou_rand.min().item() >= 0.0 and iou_rand.max().item() <= 1.0,
        f"IoU in [0,1]: [{iou_rand.min().item():.4f}, {iou_rand.max().item():.4f}]",
    )

    # =================================================================== #
    #  D. Aggregate Results
    # =================================================================== #
    print("\n--- D. Aggregate Results ---", flush=True)

    od_step = torch.arange(1, T_H + 1, dtype=torch.float32) * 0.01  # synthetic
    iou_step = torch.ones(T_H) * 0.5

    res = aggregate_results(od_step, iou_step)

    expected_keys = {
        "fps", "T_H", "time_labels", "od_per_step", "iou_per_step",
        "od_short_term", "od_long_term", "od_overall",
        "iou_short_term", "iou_long_term", "iou_overall",
    }
    check(expected_keys.issubset(res.keys()), "All expected keys present")

    # Short-term: indices 0,1,2,3 → values 0.01, 0.02, 0.03, 0.04
    expected_short = (0.01 + 0.02 + 0.03 + 0.04) / 4
    check(
        abs(res["od_short_term"] - expected_short) < 1e-5,
        f"Short-term OD={res['od_short_term']:.6f} ≈ {expected_short:.6f}",
    )

    # Long-term: indices 9..24 → values 0.10, 0.11, ... 0.25
    expected_long = sum((i + 1) * 0.01 for i in range(9, 25)) / 16
    check(
        abs(res["od_long_term"] - expected_long) < 1e-5,
        f"Long-term OD={res['od_long_term']:.6f} ≈ {expected_long:.6f}",
    )

    expected_overall = sum((i + 1) * 0.01 for i in range(25)) / 25
    check(
        abs(res["od_overall"] - expected_overall) < 1e-5,
        f"Overall OD={res['od_overall']:.6f} ≈ {expected_overall:.6f}",
    )

    # =================================================================== #
    #  E. Integration (mini dry-run)
    # =================================================================== #
    print("\n--- E. Integration ---", flush=True)

    D_P_SMALL = 8
    model = STARVP(
        d_c=32, n_heads=4, d_pe=17, d_te=15, d_g=16,
        lstm_hidden_dim=32, lstm_num_layers=1,
        spatial_enc_layers=1, spatial_dec_layers=1,
        temporal_enc_layers=1, temporal_dec_layers=1,
        normalize_output=True,
    )

    test_loader = _make_dummy_loader(
        batch_size=4, t_m=T_M, t_h=T_H, d_p=D_P_SMALL, n_samples=16,
    )

    results = evaluate(model, test_loader, torch.device("cpu"))

    check(
        len(results["od_per_step"]) == T_H,
        f"Per-step OD has {len(results['od_per_step'])} == {T_H} elements",
    )
    check(
        len(results["iou_per_step"]) == T_H,
        f"Per-step IoU has {len(results['iou_per_step'])} == {T_H} elements",
    )
    check(
        all(v > 0 for v in results["od_per_step"]),
        f"All OD > 0: min={min(results['od_per_step']):.4f}",
    )
    check(
        all(0 <= v <= 1 for v in results["iou_per_step"]),
        f"All IoU in [0,1]: [{min(results['iou_per_step']):.4f}, {max(results['iou_per_step']):.4f}]",
    )

    print_results(results)
    check(True, "print_results() ran without error")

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
    run_evaluation(args)


if __name__ == "__main__":
    main()
