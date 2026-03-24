"""
=============================================================================
STAR-VP Dataset — Preprocessing + Sliding-Window Dataset + DataLoaders
=============================================================================

Paper:  Section 4.1.1 (Datasets), Section 4.1 (Setup)
        "unified evaluation framework … sampling period: 0.2s; viewpoint
         representation: 3D coordinates on the unit sphere"

This file contains everything needed to go from raw data to training-ready
PyTorch DataLoaders for the STAR-VP model.

TWO-STAGE PIPELINE:

    Stage A — Preprocessing (run once, saves to disk):

        1. Head tracking:
             combined.csv → align to 30fps → Euler-to-3D → 5fps
             Output: head_3d [N_5fps, 3] per participant-video  (.pt)

        2. Saliency:
             PAVER saliency [N_30fps, 224, 448] → 5fps → SalMapProcessor
             Output: sal_xyz [N_5fps, D_P=128, 4] per video  (.pt)

    Stage B — Dataset class (fast loading from pre-processed .pt):

        Sliding window over each participant-video session:
            past_positions   = head_3d[t-T_M : t]            [15, 3]
            future_positions = head_3d[t : t+T_H]            [25, 3]  (target)
            sal_xyz_window   = sal_xyz[t-T_M : t+T_H]        [40, 128, 4]

        Split by participant (train / val / test).

INPUT DATA LAYOUT (expected on disk):

    DataCollectionEyeHeadFaceCombined/
    ├── P001/
    │   ├── video_01_Weekly_Idol-Dancing/
    │   │   └── combined.csv
    │   ├── video_12_LOSC_Football/
    │   │   └── combined.csv
    │   └── ...
    ├── P002/
    │   └── ...
    └── ...

    PAVER/code/qual/
    ├── exp1_video_08_LOSC_Football_saliency.pt       [N_30fps, 224, 448]
    ├── exp2_video_01_Weekly_Idol-Dancing_saliency.pt  [N_30fps, 224, 448]
    └── ...

OUTPUT (pre-processed):

    star_vp/processed_data/
    ├── head/
    │   ├── P001__video_12_LOSC_Football.pt    {head_3d: [N_5fps, 3]}
    │   └── ...
    ├── saliency/
    │   ├── LOSC_Football.pt                   {sal_xyz: [N_5fps, 128, 4]}
    │   └── ...
    └── metadata.json                           session list, frame counts
=============================================================================
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger("star_vp.dataset")


# ============================================================================ #
#  Configuration
# ============================================================================ #

VIDEO_FPS = 30
TARGET_FPS = 5
DOWNSAMPLE_STEP = VIDEO_FPS // TARGET_FPS   # 6

T_M_DEFAULT = 15
T_H_DEFAULT = 25

# Map from video content name (extracted from folder name "video_XX_<content>")
# to the raw PAVER saliency filename in PAVER/code/qual/.
VIDEO_CONTENT_TO_PAVER_SALIENCY = {
    "Weekly_Idol-Dancing":         "exp2_video_01_Weekly_Idol-Dancing_saliency.pt",
    "Damai_Music_Live-Vocie_Toy":  "exp2_video_02_Damai_Music_Live-Vocie_Toy_saliency.pt",
    "Rio_Olympics_VR_Interview":    "exp2_video_12_Rio_Olympics_VR_Interview_saliency.pt",
    "Female_Basketball_Match":      "exp2_video_04_Female_Basketball_Match_saliency.pt",
    "SHOWTIME_Boxing":              "exp2_video_05_SHOWTIME_Boxing_saliency.pt",
    "Rosa_Khutor_Ski_360":          "exp1_video_06_Rosa_Khutor_Ski_360_saliency.pt",
    "Hammerhead_Shark_NatGeo_360":  "exp2_video_07_Hammerhead_Shark_NatGeo_360_saliency.pt",
    "Freestyle_Skiing":             "exp1_video_02_Freestyle_Skiing_saliency.pt",
    "Google_Spotlight-HELP":        "exp1_video_03_Google_Spotlight-HELP_saliency.pt",
    "Deep_Ocean_Horror_360":        "exp2_video_09_Deep_Ocean_Horror_360_saliency.pt",
    "GoPro_VR-Tahiti_Surf":         "exp1_video_05_GoPro_VR-Tahiti_Surf_saliency.pt",
    "LOSC_Football":                "exp1_video_08_LOSC_Football_saliency.pt",
    "Jungle_Book_360":              "exp2_video_11_Jungle_Book_360_saliency.pt",
    "Death_Note_VR":                "exp2_video_10_Death_Note_VR_saliency.pt",
}


# ============================================================================ #
#  Utility Functions
# ============================================================================ #

def extract_content_name(video_folder_name: str) -> str | None:
    """Extract content name from folder: 'video_12_LOSC_Football' → 'LOSC_Football'."""
    match = re.match(r"video_\d{2}_(.*)", video_folder_name)
    return match.group(1) if match else None


def euler_to_unit_vector(yaw_deg: np.ndarray, pitch_deg: np.ndarray) -> np.ndarray:
    """
    Convert head Euler angles (yaw, pitch in degrees) to 3D unit vectors
    using the physics spherical convention consistent with the paper's Eq. 1.

    Mapping:
        θ (azimuthal) = yaw   → horizontal rotation
        φ (polar)     = π/2 - pitch  → measured from z-axis

    Result:
        x = cos(yaw) · cos(pitch)
        y = sin(yaw) · cos(pitch)
        z = sin(pitch)

    Conventions:
        yaw=0°, pitch=0°  → (1, 0, 0)   forward
        yaw=0°, pitch=90° → (0, 0, 1)   up / north pole
        yaw=90°, pitch=0° → (0, 1, 0)   left

    This is consistent with the saliency coordinate system in SalMapProcessor
    (Eq. 1), where the equator front corresponds to (1, 0, 0).
    """
    yaw_rad = np.deg2rad(yaw_deg)
    pitch_rad = np.deg2rad(pitch_deg)
    cos_pitch = np.cos(pitch_rad)

    x = np.cos(yaw_rad) * cos_pitch
    y = np.sin(yaw_rad) * cos_pitch
    z = np.sin(pitch_rad)

    return np.stack([x, y, z], axis=-1).astype(np.float32)


def _align_to_video_frames(df: pd.DataFrame) -> pd.DataFrame:
    """Align ~72Hz tracking data to 30fps video frames by averaging within each frame."""
    df = df[df["VideoFrame"] >= 0].copy()
    if df.empty:
        return df
    grouped = df.groupby("VideoFrame").mean(numeric_only=True)
    full_index = pd.RangeIndex(0, int(grouped.index.max()) + 1, name="VideoFrame")
    aligned = grouped.reindex(full_index)
    aligned = aligned.ffill().bfill()
    return aligned


# ============================================================================ #
#  Preprocessing — Head Tracking
# ============================================================================ #

def preprocess_head_tracking(
    data_root: str | Path,
    output_dir: str | Path,
    target_fps: int = TARGET_FPS,
) -> dict[str, Any]:
    """
    Process all combined.csv files into per-session head_3d .pt files at 5fps.

    Args:
        data_root:   Path to DataCollectionEyeHeadFaceCombined/.
        output_dir:  Where to save processed .pt files (creates head/ subdir).
        target_fps:  Target frames per second (default 5).

    Returns:
        Dictionary with processing statistics.
    """
    data_root = Path(data_root)
    head_dir = Path(output_dir) / "head"
    head_dir.mkdir(parents=True, exist_ok=True)

    step = VIDEO_FPS // target_fps
    stats: dict[str, Any] = {"sessions": [], "skipped": [], "total_frames_5fps": 0}

    participant_dirs = sorted(
        p for p in data_root.iterdir()
        if p.is_dir() and re.match(r"P\d{3}", p.name)
    )

    for p_dir in participant_dirs:
        participant = p_dir.name
        video_dirs = sorted(
            v for v in p_dir.iterdir()
            if v.is_dir() and v.name.startswith("video_")
        )

        for v_dir in video_dirs:
            content = extract_content_name(v_dir.name)
            if content is None or content not in VIDEO_CONTENT_TO_PAVER_SALIENCY:
                stats["skipped"].append(f"{participant}/{v_dir.name}: unknown content")
                continue

            csv_path = v_dir / "combined.csv"
            if not csv_path.exists():
                stats["skipped"].append(f"{participant}/{v_dir.name}: no combined.csv")
                continue

            try:
                df = pd.read_csv(csv_path, usecols=["VideoFrame", "HeadYaw", "HeadPitch"])
                aligned = _align_to_video_frames(df)
                if aligned.empty or len(aligned) < (T_M_DEFAULT + T_H_DEFAULT) * step:
                    stats["skipped"].append(f"{participant}/{v_dir.name}: too short")
                    continue

                head_3d_30fps = euler_to_unit_vector(
                    aligned["HeadYaw"].values,
                    aligned["HeadPitch"].values,
                )

                head_3d_5fps = head_3d_30fps[::step]
                head_3d_tensor = torch.from_numpy(head_3d_5fps)

                norms = head_3d_tensor.norm(dim=-1)
                head_3d_tensor = head_3d_tensor / norms.unsqueeze(-1).clamp(min=1e-8)

                session_key = f"{participant}__{v_dir.name}"
                out_path = head_dir / f"{session_key}.pt"
                torch.save({
                    "head_3d": head_3d_tensor,
                    "participant": participant,
                    "video_folder": v_dir.name,
                    "content_name": content,
                    "num_frames_30fps": len(aligned),
                    "num_frames_5fps": len(head_3d_tensor),
                    "target_fps": target_fps,
                }, out_path)

                stats["sessions"].append({
                    "key": session_key,
                    "participant": participant,
                    "content": content,
                    "n_frames_5fps": len(head_3d_tensor),
                })
                stats["total_frames_5fps"] += len(head_3d_tensor)

            except Exception as e:
                stats["skipped"].append(f"{participant}/{v_dir.name}: error {e}")
                logger.warning("Failed %s/%s: %s", participant, v_dir.name, e)

    logger.info(
        "Head preprocessing: %d sessions, %d skipped, %d total frames (5fps)",
        len(stats["sessions"]), len(stats["skipped"]), stats["total_frames_5fps"],
    )
    return stats


# ============================================================================ #
#  Preprocessing — Saliency
# ============================================================================ #

def preprocess_saliency(
    paver_dir: str | Path,
    output_dir: str | Path,
    target_fps: int = TARGET_FPS,
    sal_height: int = 224,
    sal_width: int = 448,
) -> dict[str, Any]:
    """
    Process raw PAVER saliency maps into STAR-VP sal_xyz .pt files at 5fps.

    For each video, loads the raw [N_30fps, H, W] saliency, downsamples to
    5fps, and runs SalMapProcessor frame-by-frame for memory efficiency.

    Args:
        paver_dir:    Path to directory with *_saliency.pt files.
        output_dir:   Where to save processed files (creates saliency/ subdir).
        target_fps:   Target frames per second.
        sal_height:   Saliency map height (PAVER default: 224).
        sal_width:    Saliency map width (PAVER default: 448).

    Returns:
        Dictionary with processing statistics.
    """
    from .models.salmap_processor import SalMapProcessor

    paver_dir = Path(paver_dir)
    sal_dir = Path(output_dir) / "saliency"
    sal_dir.mkdir(parents=True, exist_ok=True)

    step = VIDEO_FPS // target_fps
    processor = SalMapProcessor(
        top_threshold=20_480,
        subsample_rate=1.0 / 160.0,
        height=sal_height,
        width=sal_width,
    )

    stats: dict[str, Any] = {"videos": [], "skipped": [], "total_frames_5fps": 0}

    for content_name, saliency_filename in VIDEO_CONTENT_TO_PAVER_SALIENCY.items():
        sal_path = paver_dir / saliency_filename
        if not sal_path.exists():
            stats["skipped"].append(f"{content_name}: {sal_path} not found")
            continue

        try:
            raw_sal = torch.load(sal_path, map_location="cpu", weights_only=False)
            if not isinstance(raw_sal, torch.Tensor):
                stats["skipped"].append(f"{content_name}: not a tensor")
                continue

            n_30fps = raw_sal.shape[0]

            # Process frame-by-frame at 5fps for memory efficiency
            sal_xyz_frames: list[torch.Tensor] = []
            for i in range(0, n_30fps, step):
                frame = raw_sal[i]                      # [H, W]
                s_xyz_frame = processor(frame)           # [D_P, 4]
                sal_xyz_frames.append(s_xyz_frame)

            sal_xyz = torch.stack(sal_xyz_frames, dim=0)  # [N_5fps, D_P, 4]

            out_path = sal_dir / f"{content_name}.pt"
            torch.save({
                "sal_xyz": sal_xyz,
                "content_name": content_name,
                "num_frames_30fps": n_30fps,
                "num_frames_5fps": len(sal_xyz),
                "d_p": sal_xyz.shape[1],
                "target_fps": target_fps,
            }, out_path)

            stats["videos"].append({
                "content": content_name,
                "n_frames_5fps": len(sal_xyz),
                "d_p": sal_xyz.shape[1],
            })
            stats["total_frames_5fps"] += len(sal_xyz)
            logger.info(
                "Saliency %s: %d → %d frames", content_name, n_30fps, len(sal_xyz),
            )

        except Exception as e:
            stats["skipped"].append(f"{content_name}: error {e}")
            logger.warning("Failed saliency %s: %s", content_name, e)

    logger.info(
        "Saliency preprocessing: %d videos, %d skipped",
        len(stats["videos"]), len(stats["skipped"]),
    )
    return stats


def preprocess_all(
    data_root: str | Path,
    paver_dir: str | Path,
    output_dir: str | Path,
    target_fps: int = TARGET_FPS,
) -> dict[str, Any]:
    """Run both head tracking and saliency preprocessing, save metadata."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    head_stats = preprocess_head_tracking(data_root, output_dir, target_fps)
    sal_stats = preprocess_saliency(paver_dir, output_dir, target_fps)

    metadata = {
        "target_fps": target_fps,
        "t_m_default": T_M_DEFAULT,
        "t_h_default": T_H_DEFAULT,
        "head": head_stats,
        "saliency": sal_stats,
    }

    meta_path = output_dir / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    return metadata


# ============================================================================ #
#  Dataset
# ============================================================================ #

class STARVPDataset(Dataset):
    """
    Sliding-window dataset for STAR-VP training and evaluation.

    Each sample yields:
        past_positions   [T_M, 3]          past head 3D unit vectors
        sal_xyz          [T_M+T_H, D_P, 4] saliency for full window
        future_positions [T_H, 3]          ground truth future positions

    Loads from pre-processed .pt files (output of preprocess_all).
    """

    def __init__(
        self,
        processed_dir: str | Path,
        participants: list[str] | None = None,
        t_m: int = T_M_DEFAULT,
        t_h: int = T_H_DEFAULT,
    ):
        """
        Args:
            processed_dir:  Path with head/ and saliency/ subdirectories.
            participants:   List of participant IDs (e.g., ['P001', 'P002']).
                           If None, use all available.
            t_m:            Past timesteps (default 15).
            t_h:            Future timesteps (default 25).
        """
        super().__init__()
        self.processed_dir = Path(processed_dir)
        self.t_m = t_m
        self.t_h = t_h
        self.t_total = t_m + t_h

        head_dir = self.processed_dir / "head"
        sal_dir = self.processed_dir / "saliency"

        if not head_dir.exists():
            raise FileNotFoundError(f"Head data directory not found: {head_dir}")
        if not sal_dir.exists():
            raise FileNotFoundError(f"Saliency data directory not found: {sal_dir}")

        # Load all saliency data (per video, shared across participants)
        self._sal_xyz: dict[str, torch.Tensor] = {}
        for sal_file in sorted(sal_dir.glob("*.pt")):
            data = torch.load(sal_file, map_location="cpu", weights_only=False)
            content = data["content_name"]
            self._sal_xyz[content] = data["sal_xyz"]   # [N_5fps, D_P, 4]

        # Load head tracking data and enumerate valid sliding windows
        self._head_3d: dict[str, torch.Tensor] = {}
        self.samples: list[tuple[str, str, int]] = []

        for head_file in sorted(head_dir.glob("*.pt")):
            data = torch.load(head_file, map_location="cpu", weights_only=False)
            participant = data["participant"]
            content = data["content_name"]
            session_key = data.get(
                "session_key",
                f"{participant}__{data['video_folder']}",
            )

            if participants is not None and participant not in participants:
                continue

            if content not in self._sal_xyz:
                continue

            head_3d = data["head_3d"]                  # [N_head, 3]
            sal_xyz = self._sal_xyz[content]           # [N_sal, D_P, 4]

            # Truncate to min length for safety
            n_usable = min(len(head_3d), len(sal_xyz))
            if n_usable < self.t_total:
                continue

            self._head_3d[session_key] = head_3d[:n_usable]

            # Enumerate valid window start positions:
            # t is the boundary between past and future.
            # past  = [t-T_M, t)  → need t >= T_M
            # future = [t, t+T_H) → need t+T_H <= n_usable
            for t in range(t_m, n_usable - t_h + 1):
                self.samples.append((session_key, content, t))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        session_key, content, t = self.samples[idx]

        head_3d = self._head_3d[session_key]
        sal_xyz = self._sal_xyz[content]

        past_positions = head_3d[t - self.t_m : t]                # [T_M, 3]
        future_positions = head_3d[t : t + self.t_h]              # [T_H, 3]
        sal_window = sal_xyz[t - self.t_m : t + self.t_h]        # [T_total, D_P, 4]

        return {
            "past_positions": past_positions,
            "sal_xyz": sal_window,
            "target": future_positions,
        }

    def get_session_info(self) -> dict[str, int]:
        """Return number of samples per session key."""
        counts: dict[str, int] = {}
        for session_key, _, _ in self.samples:
            counts[session_key] = counts.get(session_key, 0) + 1
        return counts

    def __repr__(self) -> str:
        return (
            f"STARVPDataset(samples={len(self.samples)}, "
            f"sessions={len(self._head_3d)}, "
            f"videos={len(self._sal_xyz)}, "
            f"t_m={self.t_m}, t_h={self.t_h})"
        )


# ============================================================================ #
#  DataLoader Creation
# ============================================================================ #

DEFAULT_TRAIN_PARTICIPANTS = [f"P{i:03d}" for i in range(1, 20)]    # P001–P019
DEFAULT_VAL_PARTICIPANTS = [f"P{i:03d}" for i in range(20, 22)]     # P020–P021
DEFAULT_TEST_PARTICIPANTS = [f"P{i:03d}" for i in range(22, 25)]    # P022–P024


def create_dataloaders(
    processed_dir: str | Path,
    t_m: int = T_M_DEFAULT,
    t_h: int = T_H_DEFAULT,
    batch_size: int = 32,
    num_workers: int = 4,
    train_participants: list[str] | None = None,
    val_participants: list[str] | None = None,
    test_participants: list[str] | None = None,
) -> dict[str, DataLoader]:
    """
    Create train/val/test DataLoaders with participant-based split.

    Returns:
        Dict with keys 'train', 'val', 'test' mapping to DataLoaders.
    """
    if train_participants is None:
        train_participants = DEFAULT_TRAIN_PARTICIPANTS
    if val_participants is None:
        val_participants = DEFAULT_VAL_PARTICIPANTS
    if test_participants is None:
        test_participants = DEFAULT_TEST_PARTICIPANTS

    loaders: dict[str, DataLoader] = {}

    for split_name, pids, shuffle in [
        ("train", train_participants, True),
        ("val", val_participants, False),
        ("test", test_participants, False),
    ]:
        ds = STARVPDataset(
            processed_dir=processed_dir,
            participants=pids,
            t_m=t_m,
            t_h=t_h,
        )
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(split_name == "train"),
        )
        logger.info("Split '%s': %d samples, %d sessions", split_name, len(ds), len(ds._head_3d))

    return loaders


# ============================================================================ #
#  Self-Test
# ============================================================================ #

def _self_test() -> bool:
    """
    Comprehensive verification of the STAR-VP dataset pipeline.

    Uses synthetic data to test everything without requiring real data on disk.

    Tests:
      A — euler_to_unit_vector
        1.  yaw=0, pitch=0 → (1, 0, 0)
        2.  yaw=0, pitch=90 → (0, 0, 1)
        3.  yaw=90, pitch=0 → (0, 1, 0)
        4.  Output is unit vectors
        5.  Batch conversion works

      B — extract_content_name
        6.  'video_12_LOSC_Football' → 'LOSC_Football'
        7.  'video_01_Weekly_Idol-Dancing' → 'Weekly_Idol-Dancing'
        8.  'invalid_name' → None

      C — _align_to_video_frames
        9.  Groups by VideoFrame correctly
       10.  Fills missing frames
       11.  Drops VideoFrame < 0

      D — STARVPDataset with synthetic data
       12.  Dataset loads from synthetic processed dir
       13.  Correct number of samples (sliding window count)
       14.  Sample shapes: past [T_M, 3], sal [T_total, D_P, 4], target [T_H, 3]
       15.  Past positions are unit vectors
       16.  Target positions are unit vectors
       17.  Saliency has correct D_P
       18.  Different participants give different samples

      E — Sliding window correctness
       19.  First window starts at t=T_M
       20.  Last window ends at N-T_H
       21.  Windows are consecutive
       22.  No overlap between past and future
       23.  sal_xyz window covers full T_M+T_H span

      F — DataLoader integration
       24.  Batch collation works
       25.  Batch shapes correct: [B, T_M, 3], [B, T_total, D_P, 4], [B, T_H, 3]
       26.  Multiple batches iterate correctly

      G — Edge cases
       27.  Session with exactly T_M+T_H frames → 1 sample
       28.  Session shorter than T_M+T_H → 0 samples (skipped)
       29.  Empty participant list → 0 samples
       30.  Participant filtering works

      H — Configuration
       31.  Video mapping has 14 entries
       32.  Default split covers P001–P024
       33.  No overlap between splits
    """
    import shutil
    import tempfile

    torch.manual_seed(42)
    np.random.seed(42)

    T_M = 15
    T_H = 25
    T_TOTAL = T_M + T_H
    D_P = 128

    all_passed = True
    test_num = 0

    def check(condition: bool, name: str) -> None:
        nonlocal all_passed, test_num
        test_num += 1
        status = "OK" if condition else "FAIL"
        print(f"  [{test_num:>2}] {name}: {status}")
        if not condition:
            all_passed = False

    print("=" * 72)
    print("STAR-VP Dataset Self-Test")
    print("=" * 72)

    # =================================================================== #
    #  Test Group A: euler_to_unit_vector
    # =================================================================== #
    print("\n--- A. euler_to_unit_vector ---")

    v = euler_to_unit_vector(np.array([0.0]), np.array([0.0]))[0]
    check(np.allclose(v, [1, 0, 0], atol=1e-5), f"yaw=0,pitch=0 → {v}")

    v = euler_to_unit_vector(np.array([0.0]), np.array([90.0]))[0]
    check(np.allclose(v, [0, 0, 1], atol=1e-5), f"yaw=0,pitch=90 → {v}")

    v = euler_to_unit_vector(np.array([90.0]), np.array([0.0]))[0]
    check(np.allclose(v, [0, 1, 0], atol=1e-5), f"yaw=90,pitch=0 → {v}")

    yaws = np.random.uniform(-180, 180, 100)
    pitchs = np.random.uniform(-90, 90, 100)
    vecs = euler_to_unit_vector(yaws, pitchs)
    norms = np.linalg.norm(vecs, axis=-1)
    check(np.allclose(norms, 1.0, atol=1e-5), f"Unit vectors: norms [{norms.min():.6f}, {norms.max():.6f}]")
    check(vecs.shape == (100, 3), f"Batch shape: {vecs.shape}")

    # =================================================================== #
    #  Test Group B: extract_content_name
    # =================================================================== #
    print("\n--- B. extract_content_name ---")

    check(
        extract_content_name("video_12_LOSC_Football") == "LOSC_Football",
        "video_12_LOSC_Football → LOSC_Football",
    )
    check(
        extract_content_name("video_01_Weekly_Idol-Dancing") == "Weekly_Idol-Dancing",
        "video_01_Weekly_Idol-Dancing → Weekly_Idol-Dancing",
    )
    check(
        extract_content_name("invalid_name") is None,
        "invalid_name → None",
    )

    # =================================================================== #
    #  Test Group C: _align_to_video_frames
    # =================================================================== #
    print("\n--- C. _align_to_video_frames ---")

    df = pd.DataFrame({
        "VideoFrame": [-1, -1, 0, 0, 1, 3],
        "HeadYaw": [999, 999, 10, 20, 30, 40],
        "HeadPitch": [999, 999, 5, 15, 25, 35],
    })
    aligned = _align_to_video_frames(df)
    check(len(aligned) == 4, f"4 frames (0,1,2,3): got {len(aligned)}")
    check(
        abs(aligned.loc[0, "HeadYaw"] - 15.0) < 1e-5,
        f"Frame 0 HeadYaw = mean(10,20) = {aligned.loc[0, 'HeadYaw']:.1f}",
    )
    check(
        abs(aligned.loc[2, "HeadYaw"] - 30.0) < 1e-5,
        "Missing frame 2 filled (ffill from frame 1)",
    )

    # =================================================================== #
    #  Create synthetic processed data for remaining tests
    # =================================================================== #
    tmpdir = tempfile.mkdtemp(prefix="starvp_test_")
    try:
        head_dir = Path(tmpdir) / "head"
        sal_dir = Path(tmpdir) / "saliency"
        head_dir.mkdir()
        sal_dir.mkdir()

        N_FRAMES = 100  # 100 frames at 5fps = 20 seconds
        content = "LOSC_Football"

        # Synthetic saliency
        sal_xyz_synth = torch.randn(N_FRAMES, D_P, 4)
        torch.save({
            "sal_xyz": sal_xyz_synth,
            "content_name": content,
            "num_frames_30fps": N_FRAMES * DOWNSAMPLE_STEP,
            "num_frames_5fps": N_FRAMES,
            "d_p": D_P,
            "target_fps": TARGET_FPS,
        }, sal_dir / f"{content}.pt")

        # Synthetic head data for 3 participants
        for pid in ["P001", "P002", "P022"]:
            head_3d = F.normalize(torch.randn(N_FRAMES, 3), dim=-1)
            torch.save({
                "head_3d": head_3d,
                "participant": pid,
                "video_folder": "video_12_LOSC_Football",
                "content_name": content,
                "num_frames_30fps": N_FRAMES * DOWNSAMPLE_STEP,
                "num_frames_5fps": N_FRAMES,
                "target_fps": TARGET_FPS,
            }, head_dir / f"{pid}__video_12_LOSC_Football.pt")

        # Short session (too short)
        head_3d_short = F.normalize(torch.randn(30, 3), dim=-1)
        torch.save({
            "head_3d": head_3d_short,
            "participant": "P001",
            "video_folder": "video_01_Weekly_Idol-Dancing",
            "content_name": "Weekly_Idol-Dancing",
            "num_frames_30fps": 180,
            "num_frames_5fps": 30,
            "target_fps": TARGET_FPS,
        }, head_dir / "P001__video_01_Weekly_Idol-Dancing.pt")

        # Saliency for short content too
        torch.save({
            "sal_xyz": torch.randn(30, D_P, 4),
            "content_name": "Weekly_Idol-Dancing",
            "num_frames_30fps": 180,
            "num_frames_5fps": 30,
            "d_p": D_P,
            "target_fps": TARGET_FPS,
        }, sal_dir / "Weekly_Idol-Dancing.pt")

        # =================================================================== #
        #  Test Group D: STARVPDataset with synthetic data
        # =================================================================== #
        print("\n--- D. Dataset loading ---")

        ds = STARVPDataset(tmpdir, participants=["P001", "P002", "P022"], t_m=T_M, t_h=T_H)
        check(len(ds) > 0, f"Dataset has {len(ds)} samples")

        # Expected: 3 participants × 1 valid video with N=100 frames
        # Per session: t ranges from T_M=15 to N-T_H=75 → 61 windows
        # Short video (30 frames, but 30 < T_M+T_H=40 for Weekly_Idol): 0 windows
        # But P001 has Weekly_Idol with sal too (30 frames < 40 → skip)
        # So: 3 sessions × 61 = 183 (for the 100-frame LOSC)
        expected_per_session = N_FRAMES - T_M - T_H + 1   # 100-15-25+1 = 61
        expected_total = 3 * expected_per_session           # 183
        check(
            len(ds) == expected_total,
            f"Sliding windows: {len(ds)} == {expected_total}",
        )

        sample = ds[0]
        check(
            tuple(sample["past_positions"].shape) == (T_M, 3),
            f"past shape: {tuple(sample['past_positions'].shape)}",
        )
        check(
            tuple(sample["sal_xyz"].shape) == (T_TOTAL, D_P, 4),
            f"sal shape: {tuple(sample['sal_xyz'].shape)}",
        )
        check(
            tuple(sample["target"].shape) == (T_H, 3),
            f"target shape: {tuple(sample['target'].shape)}",
        )

        past_norms = sample["past_positions"].norm(dim=-1)
        check(
            torch.allclose(past_norms, torch.ones_like(past_norms), atol=1e-4),
            "Past positions are unit vectors",
        )

        target_norms = sample["target"].norm(dim=-1)
        check(
            torch.allclose(target_norms, torch.ones_like(target_norms), atol=1e-4),
            "Target positions are unit vectors",
        )

        check(sample["sal_xyz"].shape[1] == D_P, f"D_P = {sample['sal_xyz'].shape[1]}")

        # Different participants have different head_3d data
        ds_p1 = STARVPDataset(tmpdir, participants=["P001"], t_m=T_M, t_h=T_H)
        ds_p2 = STARVPDataset(tmpdir, participants=["P002"], t_m=T_M, t_h=T_H)
        s1 = ds_p1[0]["past_positions"]
        s2 = ds_p2[0]["past_positions"]
        check(not torch.equal(s1, s2), "Different participants → different data")

        # =================================================================== #
        #  Test Group E: Sliding window correctness
        # =================================================================== #
        print("\n--- E. Sliding window ---")

        ds_single = STARVPDataset(tmpdir, participants=["P001"], t_m=T_M, t_h=T_H)
        # Get the raw head_3d for this session
        raw_head = ds_single._head_3d[list(ds_single._head_3d.keys())[0]]

        first_sample = ds_single[0]
        check(
            torch.allclose(first_sample["past_positions"], raw_head[:T_M], atol=1e-6),
            "First window past = head_3d[0:15]",
        )
        check(
            torch.allclose(first_sample["target"], raw_head[T_M:T_M + T_H], atol=1e-6),
            "First window target = head_3d[15:40]",
        )

        last_sample = ds_single[len(ds_single) - 1]
        n = len(raw_head)
        check(
            torch.allclose(last_sample["target"], raw_head[n - T_H:n], atol=1e-6),
            f"Last window target = head_3d[{n - T_H}:{n}]",
        )

        # Windows are consecutive (shift by 1)
        s0 = ds_single[0]
        s1_next = ds_single[1]
        check(
            torch.allclose(s0["past_positions"][1:], s1_next["past_positions"][:-1], atol=1e-6),
            "Consecutive windows shift by 1",
        )

        # sal_xyz covers T_M+T_H = 40 frames
        check(
            first_sample["sal_xyz"].shape[0] == T_TOTAL,
            f"sal_xyz window = {first_sample['sal_xyz'].shape[0]} frames",
        )

        # =================================================================== #
        #  Test Group F: DataLoader integration
        # =================================================================== #
        print("\n--- F. DataLoader ---")

        loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)
        batch = next(iter(loader))

        B_actual = batch["past_positions"].shape[0]
        check(B_actual == 8, f"Batch size: {B_actual}")
        check(
            tuple(batch["past_positions"].shape) == (8, T_M, 3),
            f"Batch past: {tuple(batch['past_positions'].shape)}",
        )
        check(
            tuple(batch["sal_xyz"].shape) == (8, T_TOTAL, D_P, 4),
            f"Batch sal: {tuple(batch['sal_xyz'].shape)}",
        )
        check(
            tuple(batch["target"].shape) == (8, T_H, 3),
            f"Batch target: {tuple(batch['target'].shape)}",
        )

        n_batches = sum(1 for _ in DataLoader(ds, batch_size=32, shuffle=False, num_workers=0))
        expected_batches = math.ceil(len(ds) / 32)
        check(n_batches == expected_batches, f"Num batches: {n_batches} == {expected_batches}")

        # =================================================================== #
        #  Test Group G: Edge cases
        # =================================================================== #
        print("\n--- G. Edge cases ---")

        # Exact-length session: T_M+T_H=40 frames → 1 sample
        head_3d_exact = F.normalize(torch.randn(T_TOTAL, 3), dim=-1)
        torch.save({
            "head_3d": head_3d_exact,
            "participant": "P099",
            "video_folder": "video_12_LOSC_Football",
            "content_name": content,
            "num_frames_30fps": T_TOTAL * DOWNSAMPLE_STEP,
            "num_frames_5fps": T_TOTAL,
            "target_fps": TARGET_FPS,
        }, head_dir / "P099__video_12_LOSC_Football.pt")

        ds_exact = STARVPDataset(tmpdir, participants=["P099"], t_m=T_M, t_h=T_H)
        check(len(ds_exact) == 1, f"Exact-length session: {len(ds_exact)} == 1 sample")

        # Too-short session (already created: Weekly_Idol with 30 frames < 40)
        ds_short = STARVPDataset(tmpdir, participants=["P001"], t_m=T_M, t_h=T_H)
        # P001 has 2 videos: LOSC (100 frames, 61 windows) + Weekly_Idol (30 frames, 0 windows)
        check(
            len(ds_short) == expected_per_session,
            f"Short session skipped: {len(ds_short)} == {expected_per_session}",
        )

        ds_empty = STARVPDataset(tmpdir, participants=["PXXX"], t_m=T_M, t_h=T_H)
        check(len(ds_empty) == 0, "Unknown participant → 0 samples")

        # Participant filtering
        ds_filtered = STARVPDataset(tmpdir, participants=["P001"], t_m=T_M, t_h=T_H)
        ds_all = STARVPDataset(tmpdir, t_m=T_M, t_h=T_H)
        check(
            len(ds_filtered) < len(ds_all),
            f"Filtering: {len(ds_filtered)} < {len(ds_all)}",
        )

        # =================================================================== #
        #  Test Group H: Configuration
        # =================================================================== #
        print("\n--- H. Configuration ---")

        check(
            len(VIDEO_CONTENT_TO_PAVER_SALIENCY) == 14,
            f"Video mapping: {len(VIDEO_CONTENT_TO_PAVER_SALIENCY)} entries",
        )

        all_pids = set(DEFAULT_TRAIN_PARTICIPANTS + DEFAULT_VAL_PARTICIPANTS + DEFAULT_TEST_PARTICIPANTS)
        check(len(all_pids) == 24, f"Default split covers {len(all_pids)} participants")

        overlap_tv = set(DEFAULT_TRAIN_PARTICIPANTS) & set(DEFAULT_VAL_PARTICIPANTS)
        overlap_tt = set(DEFAULT_TRAIN_PARTICIPANTS) & set(DEFAULT_TEST_PARTICIPANTS)
        overlap_vt = set(DEFAULT_VAL_PARTICIPANTS) & set(DEFAULT_TEST_PARTICIPANTS)
        check(
            len(overlap_tv) == 0 and len(overlap_tt) == 0 and len(overlap_vt) == 0,
            "No overlap between train/val/test splits",
        )

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    # =================================================================== #
    #  Summary
    # =================================================================== #
    print(f"\n{'=' * 72}")
    print(f"{'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")
    print(f"Total: {test_num} tests")
    print(f"{'=' * 72}")
    return all_passed


# ============================================================================ #
#  CLI
# ============================================================================ #

if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="STAR-VP dataset preprocessing & testing")
    sub = parser.add_subparsers(dest="command")

    # preprocess subcommand
    p_pre = sub.add_parser("preprocess", help="Run preprocessing pipeline")
    p_pre.add_argument("--data-root", required=True, help="Path to DataCollectionEyeHeadFaceCombined/")
    p_pre.add_argument("--paver-dir", required=True, help="Path to PAVER saliency dir")
    p_pre.add_argument("--output-dir", default="star_vp/processed_data", help="Output directory")

    # test subcommand
    sub.add_parser("test", help="Run self-test with synthetic data")

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(name)s %(levelname)s: %(message)s")

    if args.command == "preprocess":
        metadata = preprocess_all(args.data_root, args.paver_dir, args.output_dir)
        print(f"\nDone. Sessions: {len(metadata['head']['sessions'])}, "
              f"Videos: {len(metadata['saliency']['videos'])}")
    elif args.command == "test":
        ok = _self_test()
        sys.exit(0 if ok else 1)
    else:
        parser.print_help()
        print("\nRunning self-test by default...\n")
        ok = _self_test()
        sys.exit(0 if ok else 1)
