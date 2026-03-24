"""
=============================================================================
MUSE-VP Evaluation Script  (Stage 7)
=============================================================================

Loads trained model(s), computes geodesic error (overall & per-horizon),
viewport overlap ratio, generates comparison tables and publication-quality
plots.

Usage
─────
  # Evaluate a single checkpoint
  python -m muse_vp.evaluate \
      --checkpoint runs/row8_Full_MUSE-VP/checkpoints/best.pt

  # Compare multiple ablation rows
  python -m muse_vp.evaluate \
      --checkpoint runs/row2_STAR-VP/checkpoints/best.pt \
                   runs/row5_plusEye_Spatial/checkpoints/best.pt \
                   runs/row8_Full_MUSE-VP/checkpoints/best.pt \
      --output_dir results/comparison

  # Dry run with dummy data (no dataset needed)
  python -m muse_vp.evaluate \
      --dry_run --ablation 8 --output_dir results/dry_test

Metrics (from MUSE_VP_FINAL_ARCHITECTURE.md):

    Geodesic Error (°):  mean(arccos(⟨P̂, P_gt⟩)) × 180/π
    Overlap Ratio:       area(predicted_VP ∩ actual_VP) / area(actual_VP)
    Per-Horizon Error:   error at t+1s, t+2s, t+3s, t+4s, t+5s

Expected DataLoader batch format (same as train.py):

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
import csv
import json
import logging
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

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

logger = logging.getLogger("muse_vp.evaluate")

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

FPS = 5  # sampling rate from architecture spec


# ========================================================================= #
#  Helpers (shared with train.py pattern)
# ========================================================================= #

def _batch_to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()}


def _model_forward(model: MUSEVP, batch: dict) -> torch.Tensor:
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
#  Metric 1: Geodesic error (per-timestep, per-sample)
# ========================================================================= #

@torch.no_grad()
def geodesic_error_deg(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """
    Angular error in degrees for every (sample, timestep) pair.

    Args:
        pred:   [B, T_H, 3] unit vectors
        target: [B, T_H, 3] unit vectors

    Returns:
        [B, T_H] geodesic error in degrees.
    """
    cos_sim = (pred * target).sum(dim=-1).clamp(-1 + 1e-7, 1 - 1e-7)
    return torch.acos(cos_sim) * (180.0 / math.pi)


# ========================================================================= #
#  Metric 2: Viewport overlap ratio
# ========================================================================= #

def _build_local_frame(directions: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """
    Build a right-handed orthonormal frame for each direction vector.

    Args:
        directions: [..., 3] unit vectors.

    Returns:
        right:   [..., 3]  local x-axis
        up:      [..., 3]  local y-axis
        forward: [..., 3]  local z-axis (= directions)
    """
    forward = F.normalize(directions, dim=-1)

    world_up = torch.zeros_like(forward)
    world_up[..., 1] = 1.0  # [0, 1, 0]

    nearly_parallel = (forward[..., 1].abs() > 0.999)
    fallback = torch.zeros_like(forward)
    fallback[..., 0] = 1.0  # [1, 0, 0]
    ref = torch.where(nearly_parallel.unsqueeze(-1), fallback, world_up)

    right = F.normalize(torch.linalg.cross(forward, ref), dim=-1)
    up = torch.linalg.cross(right, forward)  # already unit length

    return right, up, forward


@torch.no_grad()
def viewport_overlap_ratio(
    pred: torch.Tensor,
    target: torch.Tensor,
    fov_h_deg: float = 110.0,
    fov_v_deg: float = 90.0,
    n_h: int = 33,
    n_v: int = 33,
) -> torch.Tensor:
    """
    Viewport overlap: area(predicted_VP ∩ actual_VP) / area(actual_VP).

    Uses sampling-based approach: a grid of directions is generated inside the
    ground-truth viewport, and we count how many also fall inside the predicted
    viewport.  This is the standard evaluation method for 360° viewport
    prediction (used in STAR-VP, CMP, MFTR papers).

    The viewport is a rectangular patch on the sphere defined by horizontal
    and vertical FoV angles, matching the typical HMD display.

    Args:
        pred:       [B, T_H, 3] predicted head directions (unit vectors).
        target:     [B, T_H, 3] ground-truth head directions (unit vectors).
        fov_h_deg:  Horizontal FoV in degrees (default 110° for typical HMD).
        fov_v_deg:  Vertical FoV in degrees (default 90° for typical HMD).
        n_h:        Horizontal sample grid resolution.
        n_v:        Vertical sample grid resolution.

    Returns:
        [B, T_H] overlap ratio in [0, 1] for each (sample, timestep).
    """
    device = pred.device
    B, T_H = pred.shape[:2]

    half_h = math.radians(fov_h_deg / 2.0)
    half_v = math.radians(fov_v_deg / 2.0)

    # ---- Generate uniform grid in angular space ----
    u_vals = torch.linspace(-half_h, half_h, n_h, device=device)
    v_vals = torch.linspace(-half_v, half_v, n_v, device=device)
    grid_u, grid_v = torch.meshgrid(u_vals, v_vals, indexing="ij")  # [n_h, n_v]
    grid_u = grid_u.reshape(-1)  # [N] where N = n_h * n_v
    grid_v = grid_v.reshape(-1)

    # Direction in local frame: [sin(u)cos(v), sin(v), cos(u)cos(v)]
    cos_v = torch.cos(grid_v)
    local_dirs = torch.stack([
        torch.sin(grid_u) * cos_v,
        torch.sin(grid_v),
        torch.cos(grid_u) * cos_v,
    ], dim=-1)  # [N, 3]
    local_dirs = F.normalize(local_dirs, dim=-1)

    # ---- Build local frame for ground-truth directions ----
    right_gt, up_gt, fwd_gt = _build_local_frame(target)  # each [B, T_H, 3]

    # Convert local grid to world directions using GT frame
    # sample_world[b, t, n] = right_gt[b,t] * local_x[n]
    #                        + up_gt[b,t]    * local_y[n]
    #                        + fwd_gt[b,t]   * local_z[n]
    # right_gt: [B, T_H, 3] → [B, T_H, 1, 3]
    # local_dirs: [N, 3] → [1, 1, N, 3]
    ld = local_dirs.unsqueeze(0).unsqueeze(0)  # [1, 1, N, 3]
    sample_world = (
        right_gt.unsqueeze(2) * ld[..., 0:1]
        + up_gt.unsqueeze(2)  * ld[..., 1:2]
        + fwd_gt.unsqueeze(2) * ld[..., 2:3]
    )  # [B, T_H, N, 3]

    # ---- Check each sample against predicted viewport ----
    right_p, up_p, fwd_p = _build_local_frame(pred)  # each [B, T_H, 3]

    # Project sample directions into predicted local frame
    # proj_x = dot(sample, right_p), etc.
    proj_x = (sample_world * right_p.unsqueeze(2)).sum(dim=-1)  # [B, T_H, N]
    proj_y = (sample_world * up_p.unsqueeze(2)).sum(dim=-1)
    proj_z = (sample_world * fwd_p.unsqueeze(2)).sum(dim=-1)

    # Check if within predicted viewport
    h_angle = torch.atan2(proj_x, proj_z)
    v_angle = torch.asin(
        (proj_y / (proj_x.pow(2) + proj_y.pow(2) + proj_z.pow(2)).sqrt())
        .clamp(-1 + 1e-7, 1 - 1e-7)
    )

    in_pred = (proj_z > 0) & (h_angle.abs() < half_h) & (v_angle.abs() < half_v)
    overlap = in_pred.float().mean(dim=-1)  # [B, T_H]

    return overlap


# ========================================================================= #
#  Full evaluation on a DataLoader
# ========================================================================= #

@torch.no_grad()
def evaluate_model(
    model: MUSEVP,
    loader: DataLoader,
    device: torch.device,
    fov_h_deg: float = 110.0,
    fov_v_deg: float = 90.0,
) -> dict:
    """
    Run comprehensive evaluation.

    Returns dict with:
        geodesic_mean_deg:      float   — overall mean error in degrees
        geodesic_std_deg:       float   — std of per-sample mean error
        overlap_mean:           float   — overall mean overlap ratio
        overlap_std:            float   — std of per-sample mean overlap
        per_horizon_error_deg:  [T_H]   — mean error at each timestep (degrees)
        per_horizon_overlap:    [T_H]   — mean overlap at each timestep
        all_errors_deg:         [N, T_H] — all individual errors (for stats)
        all_overlaps:           [N, T_H] — all individual overlaps
    """
    model.eval()
    all_errors = []
    all_overlaps = []

    for batch in loader:
        batch = _batch_to_device(batch, device)
        p_hat = _model_forward(model, batch)
        target = batch["target"]

        errs = geodesic_error_deg(p_hat, target)                 # [B, T_H]
        ovlp = viewport_overlap_ratio(p_hat, target,
                                      fov_h_deg=fov_h_deg,
                                      fov_v_deg=fov_v_deg)      # [B, T_H]
        all_errors.append(errs.cpu())
        all_overlaps.append(ovlp.cpu())

    all_errors = torch.cat(all_errors, dim=0)      # [N_total, T_H]
    all_overlaps = torch.cat(all_overlaps, dim=0)

    per_sample_mean_err = all_errors.mean(dim=1)    # [N_total]
    per_sample_mean_ovlp = all_overlaps.mean(dim=1)

    return {
        "geodesic_mean_deg":     per_sample_mean_err.mean().item(),
        "geodesic_std_deg":      per_sample_mean_err.std().item(),
        "overlap_mean":          per_sample_mean_ovlp.mean().item(),
        "overlap_std":           per_sample_mean_ovlp.std().item(),
        "per_horizon_error_deg": all_errors.mean(dim=0),         # [T_H]
        "per_horizon_overlap":   all_overlaps.mean(dim=0),       # [T_H]
        "all_errors_deg":        all_errors,
        "all_overlaps":          all_overlaps,
    }


# ========================================================================= #
#  Model loading
# ========================================================================= #

def load_model_from_checkpoint(
    ckpt_path: str | Path,
    device: torch.device,
    model_kwargs_override: dict | None = None,
) -> tuple[MUSEVP, dict]:
    """
    Load a trained MUSEVP model from a checkpoint saved by train.py.

    Args:
        ckpt_path:  Path to the .pt checkpoint file.
        device:     Target device.
        model_kwargs_override: Optional overrides for model construction.

    Returns:
        (model, ckpt_info) where ckpt_info contains epoch, best_val_loss, args.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    saved_args = ckpt.get("args", {})

    ablation_row = saved_args.get("ablation", 8)
    _, factory = ABLATION_FACTORIES[ablation_row]

    kwargs = dict(
        T_M=saved_args.get("T_M", 25),
        T_H=saved_args.get("T_H", 25),
        K=saved_args.get("K", 32),
        hidden_dim=saved_args.get("hidden_dim", 128),
        num_users=saved_args.get("num_users", 24),
        d_model=saved_args.get("d_model", 64),
        n_heads=saved_args.get("n_heads", 4),
        d_ff=saved_args.get("d_ff", 256),
        d_f=saved_args.get("d_f", 16),
        gating_hidden=saved_args.get("gating_hidden", 128),
        dropout=saved_args.get("dropout", 0.1),
    )
    if model_kwargs_override:
        kwargs.update(model_kwargs_override)

    model = factory(**kwargs)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    info = {
        "epoch":         ckpt.get("epoch", -1),
        "best_val_loss": ckpt.get("best_val_loss", float("nan")),
        "ablation_row":  ablation_row,
        "ablation_name": ABLATION_FACTORIES[ablation_row][0],
        "args":          saved_args,
    }
    return model, info


# ========================================================================= #
#  Comparison table
# ========================================================================= #

def generate_comparison_table(
    results: list[dict],
    output_dir: Path | None = None,
) -> str:
    """
    Generate a formatted comparison table from evaluation results.

    Args:
        results: list of dicts, each with keys:
            name, geodesic_mean_deg, geodesic_std_deg,
            overlap_mean, overlap_std, per_horizon_error_deg.
        output_dir: if given, also writes a CSV file.

    Returns:
        Formatted table as a string.
    """
    T_H = len(results[0]["per_horizon_error_deg"])
    horizon_secs = [1.0, 2.0, 3.0, 4.0, 5.0]
    horizon_idxs = [min(int(s * FPS) - 1, T_H - 1) for s in horizon_secs]

    # Header
    header = (
        f"{'Model':<25s} | {'Geo°↓':>8s} | {'Ovlp↑':>8s}"
    )
    for s in horizon_secs:
        header += f" | {s:.0f}s°"
    divider = "-" * len(header)

    lines = [divider, header, divider]
    for r in results:
        ph = r["per_horizon_error_deg"]
        row = (
            f"{r['name']:<25s} | "
            f"{r['geodesic_mean_deg']:>7.2f}° | "
            f"{r['overlap_mean']:>7.4f}"
        )
        for idx in horizon_idxs:
            val = ph[idx].item() if isinstance(ph, torch.Tensor) else ph[idx]
            row += f" | {val:>5.2f}"
        lines.append(row)
    lines.append(divider)

    table_str = "\n".join(lines)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

        csv_path = output_dir / "comparison.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            csv_header = ["Model", "GeodesicDeg", "GeodesicStd",
                          "Overlap", "OverlapStd"]
            csv_header += [f"{s:.0f}s_deg" for s in horizon_secs]
            csv_header += [f"{s:.0f}s_overlap" for s in horizon_secs]
            w.writerow(csv_header)
            for r in results:
                ph_err = r["per_horizon_error_deg"]
                ph_ovlp = r["per_horizon_overlap"]
                csv_row = [
                    r["name"],
                    f"{r['geodesic_mean_deg']:.4f}",
                    f"{r['geodesic_std_deg']:.4f}",
                    f"{r['overlap_mean']:.6f}",
                    f"{r['overlap_std']:.6f}",
                ]
                for idx in horizon_idxs:
                    val = ph_err[idx].item() if isinstance(ph_err, torch.Tensor) else ph_err[idx]
                    csv_row.append(f"{val:.4f}")
                for idx in horizon_idxs:
                    val = ph_ovlp[idx].item() if isinstance(ph_ovlp, torch.Tensor) else ph_ovlp[idx]
                    csv_row.append(f"{val:.6f}")
                w.writerow(csv_row)
        logger.info(f"CSV saved to {csv_path}")

        json_path = output_dir / "comparison.json"
        json_data = []
        for r in results:
            entry = {
                "name":              r["name"],
                "geodesic_mean_deg": r["geodesic_mean_deg"],
                "geodesic_std_deg":  r["geodesic_std_deg"],
                "overlap_mean":      r["overlap_mean"],
                "overlap_std":       r["overlap_std"],
            }
            ph_err = r["per_horizon_error_deg"]
            ph_ovlp = r["per_horizon_overlap"]
            entry["per_horizon_error_deg"] = [
                (ph_err[i].item() if isinstance(ph_err, torch.Tensor) else ph_err[i])
                for i in range(len(ph_err))
            ]
            entry["per_horizon_overlap"] = [
                (ph_ovlp[i].item() if isinstance(ph_ovlp, torch.Tensor) else ph_ovlp[i])
                for i in range(len(ph_ovlp))
            ]
            json_data.append(entry)
        with open(json_path, "w") as f:
            json.dump(json_data, f, indent=2)
        logger.info(f"JSON saved to {json_path}")

    return table_str


# ========================================================================= #
#  Plots
# ========================================================================= #

def generate_plots(
    results: list[dict],
    output_dir: Path,
    T_H: int = 25,
):
    """
    Generate publication-quality plots for geodesic error and overlap ratio
    vs. prediction horizon.

    Saves:
        geodesic_vs_horizon.pdf   — error (deg) at each horizon step
        overlap_vs_horizon.pdf    — overlap ratio at each horizon step
        geodesic_vs_horizon.png   — raster version
        overlap_vs_horizon.png    — raster version
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed — skipping plot generation")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    time_axis = [(t + 1) / FPS for t in range(T_H)]

    # --- Publication style ---
    plt.rcParams.update({
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 14,
        "legend.fontsize": 11,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "lines.linewidth": 2.0,
        "lines.markersize": 5,
    })

    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]

    # ---- Plot 1: Geodesic Error vs. Horizon ----
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, r in enumerate(results):
        ph = r["per_horizon_error_deg"]
        vals = [ph[t].item() if isinstance(ph, torch.Tensor) else ph[t]
                for t in range(T_H)]
        marker = markers[i % len(markers)]
        ax.plot(time_axis, vals, marker=marker, markevery=FPS, label=r["name"])

    ax.set_xlabel("Prediction Horizon (seconds)")
    ax.set_ylabel("Geodesic Error (degrees)")
    ax.set_title("Geodesic Error vs. Prediction Horizon")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, time_axis[-1] + 0.1)
    ax.set_ylim(bottom=0)

    for fmt in ("pdf", "png"):
        fig.savefig(output_dir / f"geodesic_vs_horizon.{fmt}")
    plt.close(fig)
    logger.info("Saved geodesic_vs_horizon.pdf/png")

    # ---- Plot 2: Overlap Ratio vs. Horizon ----
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, r in enumerate(results):
        ph = r["per_horizon_overlap"]
        vals = [ph[t].item() if isinstance(ph, torch.Tensor) else ph[t]
                for t in range(T_H)]
        marker = markers[i % len(markers)]
        ax.plot(time_axis, vals, marker=marker, markevery=FPS, label=r["name"])

    ax.set_xlabel("Prediction Horizon (seconds)")
    ax.set_ylabel("Overlap Ratio")
    ax.set_title("Viewport Overlap vs. Prediction Horizon")
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, time_axis[-1] + 0.1)
    ax.set_ylim(-0.02, 1.02)

    for fmt in ("pdf", "png"):
        fig.savefig(output_dir / f"overlap_vs_horizon.{fmt}")
    plt.close(fig)
    logger.info("Saved overlap_vs_horizon.pdf/png")

    # ---- Plot 3: Combined dual-axis (for paper figure) ----
    if len(results) >= 2:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        for i, r in enumerate(results):
            ph_err = r["per_horizon_error_deg"]
            ph_ovlp = r["per_horizon_overlap"]
            vals_err = [ph_err[t].item() if isinstance(ph_err, torch.Tensor) else ph_err[t]
                        for t in range(T_H)]
            vals_ovlp = [ph_ovlp[t].item() if isinstance(ph_ovlp, torch.Tensor) else ph_ovlp[t]
                         for t in range(T_H)]
            marker = markers[i % len(markers)]
            ax1.plot(time_axis, vals_err, marker=marker, markevery=FPS, label=r["name"])
            ax2.plot(time_axis, vals_ovlp, marker=marker, markevery=FPS, label=r["name"])

        ax1.set_xlabel("Prediction Horizon (s)")
        ax1.set_ylabel("Geodesic Error (°)")
        ax1.set_title("(a) Geodesic Error")
        ax1.legend(loc="upper left", fontsize=9)
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(0, time_axis[-1] + 0.1)
        ax1.set_ylim(bottom=0)

        ax2.set_xlabel("Prediction Horizon (s)")
        ax2.set_ylabel("Overlap Ratio")
        ax2.set_title("(b) Viewport Overlap")
        ax2.legend(loc="lower left", fontsize=9)
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(0, time_axis[-1] + 0.1)
        ax2.set_ylim(-0.02, 1.02)

        fig.tight_layout()
        for fmt in ("pdf", "png"):
            fig.savefig(output_dir / f"combined_metrics.{fmt}")
        plt.close(fig)
        logger.info("Saved combined_metrics.pdf/png")


# ========================================================================= #
#  Dummy test loader (for --dry_run)
# ========================================================================= #

def _make_dummy_test_loader(
    batch_size: int,
    T_M: int,
    T_H: int,
    K: int,
    num_users: int,
    n_test: int = 128,
) -> DataLoader:
    data = {
        "head_3d":   F.normalize(torch.randn(n_test, T_M, 3), dim=-1),
        "eye_3d":    F.normalize(torch.randn(n_test, T_M, 3), dim=-1),
        "offset":    torch.randn(n_test, T_M, 3) * 0.3,
        "fixation":  torch.cat([
            (torch.rand(n_test, T_M, 1) > 0.4).float(),
            torch.rand(n_test, T_M, 1),
        ], dim=-1),
        "s_xyz":     F.normalize(torch.randn(n_test, T_H, K, 3), dim=-1),
        "s_weight":  torch.softmax(torch.randn(n_test, T_H, K), dim=-1),
        "e_gaze_3d": F.normalize(torch.randn(n_test, T_H, 3), dim=-1),
        "face_raw":  torch.rand(n_test, 5),
        "user_id":   torch.randint(0, num_users, (n_test,)),
        "target":    F.normalize(torch.randn(n_test, T_H, 3), dim=-1),
    }

    class _DictDataset(torch.utils.data.Dataset):
        def __init__(self, data_dict):
            self._data = data_dict
            self._len = len(next(iter(data_dict.values())))

        def __len__(self):
            return self._len

        def __getitem__(self, idx):
            return {k: v[idx] for k, v in self._data.items()}

    return DataLoader(_DictDataset(data), batch_size=batch_size, shuffle=False)


# ========================================================================= #
#  Main evaluation logic
# ========================================================================= #

def run_evaluation(args: argparse.Namespace):
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(output_dir / "evaluate.log"),
        ],
    )

    logger.info("=" * 60)
    logger.info("MUSE-VP Evaluation")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Device: {device}")
    logger.info("=" * 60)

    # ---- Data ----
    test_loader: DataLoader | None = None
    if args.dry_run:
        logger.info("DRY RUN — using dummy test data")
        test_loader = _make_dummy_test_loader(
            args.batch_size, args.T_M, args.T_H, args.K, args.num_users,
        )
    else:
        try:
            from muse_vp.dataset import create_test_dataloader
            test_loader = create_test_dataloader(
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

    logger.info(f"Test batches: {len(test_loader)}")

    # ---- Evaluate each checkpoint or ablation ----
    all_results: list[dict] = []

    if args.checkpoint:
        # Evaluate from saved checkpoints
        for ckpt_path in args.checkpoint:
            logger.info(f"\nLoading {ckpt_path} ...")
            model, info = load_model_from_checkpoint(ckpt_path, device)
            n_params = sum(p.numel() for p in model.parameters())

            logger.info(
                f"  Row {info['ablation_row']}: {info['ablation_name']}  "
                f"({n_params:,} params, epoch {info['epoch']})"
            )

            metrics = evaluate_model(
                model, test_loader, device,
                fov_h_deg=args.fov_h, fov_v_deg=args.fov_v,
            )
            metrics["name"] = info["ablation_name"]
            metrics["n_params"] = n_params
            metrics["checkpoint"] = str(ckpt_path)
            all_results.append(metrics)

            logger.info(
                f"  Geodesic: {metrics['geodesic_mean_deg']:.2f}° ± "
                f"{metrics['geodesic_std_deg']:.2f}°  |  "
                f"Overlap: {metrics['overlap_mean']:.4f} ± "
                f"{metrics['overlap_std']:.4f}"
            )

    elif args.dry_run and args.ablation:
        # Dry-run: build fresh models from factory (no weights to load)
        rows = args.ablation
        for row in rows:
            name, factory = ABLATION_FACTORIES[row]
            logger.info(f"\nBuilding row {row}: {name} (random weights) ...")

            model_kwargs = dict(
                T_M=args.T_M, T_H=args.T_H, K=args.K,
                hidden_dim=args.hidden_dim, num_users=args.num_users,
                d_model=args.d_model, n_heads=args.n_heads,
                d_ff=args.d_ff, d_f=args.d_f,
                gating_hidden=args.gating_hidden, dropout=0.0,
            )
            model = factory(**model_kwargs).to(device).eval()
            n_params = sum(p.numel() for p in model.parameters())

            metrics = evaluate_model(
                model, test_loader, device,
                fov_h_deg=args.fov_h, fov_v_deg=args.fov_v,
            )
            metrics["name"] = name
            metrics["n_params"] = n_params
            all_results.append(metrics)

            logger.info(
                f"  Geodesic: {metrics['geodesic_mean_deg']:.2f}° ± "
                f"{metrics['geodesic_std_deg']:.2f}°  |  "
                f"Overlap: {metrics['overlap_mean']:.4f} ± "
                f"{metrics['overlap_std']:.4f}"
            )

    if not all_results:
        logger.error("No models evaluated. Provide --checkpoint or --dry_run --ablation.")
        return

    # ---- Comparison table ----
    table = generate_comparison_table(all_results, output_dir)
    logger.info(f"\n{table}")

    # ---- Plots ----
    T_H = len(all_results[0]["per_horizon_error_deg"])
    generate_plots(all_results, output_dir, T_H=T_H)

    logger.info("=" * 60)
    logger.info(f"Evaluation complete. Results saved to {output_dir}")
    logger.info("=" * 60)

    return all_results


# ========================================================================= #
#  CLI
# ========================================================================= #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="MUSE-VP Evaluation Script",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    p.add_argument("--checkpoint", type=str, nargs="*", default=None,
                   help="Path(s) to checkpoint .pt file(s) to evaluate")
    p.add_argument("--dry_run", action="store_true",
                   help="Evaluate with dummy data and random-weight models")
    p.add_argument("--ablation", type=int, nargs="*", default=[2, 8],
                   help="Ablation row(s) to evaluate in dry-run mode")

    # Data
    p.add_argument("--data_dir", type=str, default="processed_data",
                   help="Path to preprocessed data")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=4)

    # Architecture (for dry-run model construction)
    p.add_argument("--T_M", type=int, default=25)
    p.add_argument("--T_H", type=int, default=25)
    p.add_argument("--K", type=int, default=32)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--num_users", type=int, default=24)
    p.add_argument("--d_model", type=int, default=64)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--d_ff", type=int, default=256)
    p.add_argument("--d_f", type=int, default=16)
    p.add_argument("--gating_hidden", type=int, default=128)

    # Viewport FoV for overlap computation
    p.add_argument("--fov_h", type=float, default=110.0,
                   help="Horizontal FoV in degrees for overlap metric")
    p.add_argument("--fov_v", type=float, default=90.0,
                   help="Vertical FoV in degrees for overlap metric")

    # Output
    p.add_argument("--output_dir", type=str, default="results",
                   help="Directory for tables, plots, and logs")
    p.add_argument("--device", type=str, default="auto")

    args = p.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    return args


def main():
    args = parse_args()
    run_evaluation(args)


if __name__ == "__main__":
    main()
