"""
==============================================================================
Visualize Saliency Maps and S_xyz Files
==============================================================================

This script helps you visualize and understand:
1. PAVER saliency maps (2D images showing "what's interesting")
2. Processed S_xyz files (3D sphere coordinates of top-K salient points)

USAGE:
  # View a saliency map as an image:
  python visualize_pt_files.py --saliency path/to/video_saliency.pt --frame 0

  # View S_xyz 3D points on a sphere:
  python visualize_pt_files.py --salxyz path/to/video_salxyz.pt --frame 0

  # Compare saliency map with its S_xyz points:
  python visualize_pt_files.py --compare --saliency path/to/saliency.pt --salxyz path/to/salxyz.pt --frame 0

  # Create animation showing saliency over time:
  python visualize_pt_files.py --saliency path/to/saliency.pt --animate --frames 0:100

  # Show statistics:
  python visualize_pt_files.py --saliency path/to/saliency.pt --stats
==============================================================================
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import argparse
import os
import math


def visualize_saliency_map(saliency_path, frame_idx=0, save_path=None):
    """
    Display a single saliency map frame as a 2D heatmap image.
    
    Args:
        saliency_path: Path to *_saliency.pt file
        frame_idx: Which frame to display (0 = first frame)
        save_path: If provided, save the image here instead of showing
    """
    print(f"\n{'='*70}")
    print(f"Visualizing Saliency Map: {os.path.basename(saliency_path)}")
    print(f"Frame: {frame_idx}")
    print(f"{'='*70}")
    
    # Load saliency tensor
    saliency = torch.load(saliency_path, map_location='cpu', weights_only=True)
    print(f"  Total frames: {saliency.shape[0]}")
    print(f"  Resolution: {saliency.shape[1]} × {saliency.shape[2]}")
    print(f"  Value range: [{saliency.min():.4f}, {saliency.max():.4f}]")
    
    if frame_idx >= saliency.shape[0]:
        print(f"  ERROR: Frame {frame_idx} doesn't exist (max: {saliency.shape[0]-1})")
        return
    
    # Extract single frame
    frame = saliency[frame_idx].numpy()  # [H, W]
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Left: Raw saliency map (equirectangular)
    im1 = axes[0].imshow(frame, cmap='hot', vmin=0, vmax=1, aspect='auto')
    axes[0].set_title(f'Saliency Map (Frame {frame_idx})\nEquirectangular Projection', 
                      fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Longitude (0° = front, 180° = back)', fontsize=12)
    axes[0].set_ylabel('Latitude (top = up, bottom = down)', fontsize=12)
    plt.colorbar(im1, ax=axes[0], label='Saliency Score')
    
    # Right: Enhanced view with grid lines
    im2 = axes[1].imshow(frame, cmap='hot', vmin=0, vmax=1, aspect='auto')
    axes[1].set_title(f'Enhanced View with Grid', fontsize=14, fontweight='bold')
    
    # Add grid lines for reference (every 45°)
    H, W = frame.shape
    for lon in [0, W//4, W//2, 3*W//4, W-1]:
        axes[1].axvline(lon, color='cyan', linestyle='--', alpha=0.5, linewidth=1)
    for lat in [0, H//4, H//2, 3*H//4, H-1]:
        axes[1].axhline(lat, color='cyan', linestyle='--', alpha=0.5, linewidth=1)
    
    # Label grid
    axes[1].text(W//2, 10, '0° (Front)', ha='center', color='cyan', fontsize=10, weight='bold')
    axes[1].text(W//4, 10, '90° (Right)', ha='center', color='cyan', fontsize=10)
    axes[1].text(3*W//4, 10, '270° (Left)', ha='center', color='cyan', fontsize=10)
    axes[1].text(W//2, H-10, '180° (Back)', ha='center', color='cyan', fontsize=10)
    
    plt.colorbar(im2, ax=axes[1], label='Saliency Score')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  ✓ Saved to: {save_path}")
    else:
        plt.show()
    
    # Print statistics
    print(f"\n  Frame {frame_idx} Statistics:")
    print(f"    Min saliency: {frame.min():.6f}")
    print(f"    Max saliency: {frame.max():.6f}")
    print(f"    Mean saliency: {frame.mean():.6f}")
    print(f"    Std dev: {frame.std():.6f}")
    print(f"    Pixels > 0.5: {(frame > 0.5).sum()} / {frame.size} ({(frame > 0.5).sum() / frame.size * 100:.1f}%)")


def visualize_salxyz_3d(salxyz_path, frame_idx=0, save_path=None):
    """
    Visualize S_xyz 3D points on a unit sphere.
    
    Args:
        salxyz_path: Path to *_salxyz.pt file
        frame_idx: Which frame to display
        save_path: If provided, save the image here
    """
    print(f"\n{'='*70}")
    print(f"Visualizing S_xyz 3D Points: {os.path.basename(salxyz_path)}")
    print(f"Frame: {frame_idx}")
    print(f"{'='*70}")
    
    # Load S_xyz data
    data = torch.load(salxyz_path, map_location='cpu', weights_only=False)
    s_xyz = data['s_xyz']  # [num_frames, K, 3]
    s_weight = data['s_weight']  # [num_frames, K]
    
    print(f"  Total frames: {s_xyz.shape[0]}")
    print(f"  Top-K points per frame: {s_xyz.shape[1]}")
    print(f"  Source: {data.get('source_file', 'unknown')}")
    
    if frame_idx >= s_xyz.shape[0]:
        print(f"  ERROR: Frame {frame_idx} doesn't exist (max: {s_xyz.shape[0]-1})")
        return
    
    # Extract frame data
    points = s_xyz[frame_idx].numpy()  # [K, 3]
    weights = s_weight[frame_idx].numpy()  # [K]
    
    # Create 3D plot
    fig = plt.figure(figsize=(16, 6))
    
    # Plot 1: 3D scatter on sphere
    ax1 = fig.add_subplot(131, projection='3d')
    
    # Draw unit sphere wireframe
    u = np.linspace(0, 2 * np.pi, 50)
    v = np.linspace(0, np.pi, 50)
    x_sphere = np.outer(np.cos(u), np.sin(v))
    y_sphere = np.outer(np.sin(u), np.sin(v))
    z_sphere = np.outer(np.ones(np.size(u)), np.cos(v))
    ax1.plot_wireframe(x_sphere, y_sphere, z_sphere, alpha=0.1, color='gray', linewidth=0.5)
    
    # Plot salient points (size = weight)
    scatter = ax1.scatter(points[:, 0], points[:, 1], points[:, 2], 
                          c=weights, cmap='hot', s=weights*500, 
                          alpha=0.8, edgecolors='black', linewidths=1)
    
    ax1.set_xlabel('X (Right)', fontsize=11)
    ax1.set_ylabel('Y (Up)', fontsize=11)
    ax1.set_zlabel('Z (Forward)', fontsize=11)
    ax1.set_title(f'Top-{points.shape[0]} Salient Points on Sphere\n(Frame {frame_idx})', 
                  fontsize=12, fontweight='bold')
    ax1.set_xlim([-1.2, 1.2])
    ax1.set_ylim([-1.2, 1.2])
    ax1.set_zlim([-1.2, 1.2])
    plt.colorbar(scatter, ax=ax1, label='Saliency Weight')
    
    # Plot 2: Yaw-Pitch view (top-down)
    ax2 = fig.add_subplot(132)
    
    # Convert 3D points to yaw/pitch
    yaw = np.arctan2(points[:, 0], points[:, 2])  # [-π, π]
    pitch = np.arcsin(np.clip(points[:, 1], -1, 1))  # [-π/2, π/2]
    
    yaw_deg = np.degrees(yaw)
    pitch_deg = np.degrees(pitch)
    
    scatter2 = ax2.scatter(yaw_deg, pitch_deg, c=weights, cmap='hot', 
                           s=weights*300, alpha=0.8, edgecolors='black', linewidths=1)
    ax2.set_xlabel('Yaw (degrees)', fontsize=11)
    ax2.set_ylabel('Pitch (degrees)', fontsize=11)
    ax2.set_title('Yaw-Pitch View', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([-180, 180])
    ax2.set_ylim([-90, 90])
    plt.colorbar(scatter2, ax=ax2, label='Saliency Weight')
    
    # Plot 3: Weight distribution
    ax3 = fig.add_subplot(133)
    sorted_weights = np.sort(weights)[::-1]
    ax3.bar(range(len(sorted_weights)), sorted_weights, color='orange', alpha=0.7)
    ax3.set_xlabel('Rank (most salient → least salient)', fontsize=11)
    ax3.set_ylabel('Saliency Weight', fontsize=11)
    ax3.set_title('Weight Distribution', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  ✓ Saved to: {save_path}")
    else:
        plt.show()
    
    # Print top-5 most salient points
    top5_idx = np.argsort(weights)[::-1][:5]
    print(f"\n  Top-5 Most Salient Points (Frame {frame_idx}):")
    print(f"  {'Rank':<6} {'X':>8} {'Y':>8} {'Z':>8} {'Weight':>8} {'Yaw(°)':>8} {'Pitch(°)':>8}")
    for rank, idx in enumerate(top5_idx, 1):
        x, y, z = points[idx]
        w = weights[idx]
        yaw_d = math.degrees(math.atan2(x, z))
        pitch_d = math.degrees(math.asin(max(-1, min(1, y))))
        print(f"  {rank:<6} {x:>8.4f} {y:>8.4f} {z:>8.4f} {w:>8.4f} {yaw_d:>8.2f} {pitch_d:>8.2f}")


def compare_saliency_and_salxyz(saliency_path, salxyz_path, frame_idx=0, save_path=None):
    """
    Side-by-side comparison: saliency map vs its S_xyz points projected back.
    """
    print(f"\n{'='*70}")
    print(f"Comparing Saliency Map with S_xyz Points")
    print(f"Frame: {frame_idx}")
    print(f"{'='*70}")
    
    # Load both files
    saliency = torch.load(saliency_path, map_location='cpu', weights_only=True)
    data = torch.load(salxyz_path, map_location='cpu', weights_only=False)
    s_xyz = data['s_xyz']
    s_weight = data['s_weight']
    
    if frame_idx >= saliency.shape[0] or frame_idx >= s_xyz.shape[0]:
        print("  ERROR: Frame index out of range")
        return
    
    sal_frame = saliency[frame_idx].numpy()  # [H, W]
    points = s_xyz[frame_idx].numpy()  # [K, 3]
    weights = s_weight[frame_idx].numpy()  # [K]
    
    H, W = sal_frame.shape
    
    # Convert 3D points back to pixel coordinates
    # x = cos(φ) * sin(θ), y = sin(φ), z = cos(φ) * cos(θ)
    # θ = atan2(x, z), φ = asin(y)
    yaw = np.arctan2(points[:, 0], points[:, 2])  # [-π, π]
    pitch = np.arcsin(np.clip(points[:, 1], -1, 1))  # [-π/2, π/2]
    
    # Convert to pixel coordinates
    j_coords = (yaw / (2 * np.pi) + 0.5) * W  # [0, W]
    i_coords = ((np.pi/2 - pitch) / np.pi) * H  # [0, H]
    j_coords = np.clip(j_coords, 0, W-1).astype(int)
    i_coords = np.clip(i_coords, 0, H-1).astype(int)
    
    # Create comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Left: Original saliency map
    im1 = axes[0].imshow(sal_frame, cmap='hot', vmin=0, vmax=1, aspect='auto')
    axes[0].set_title(f'Original Saliency Map (Frame {frame_idx})', 
                      fontsize=14, fontweight='bold')
    plt.colorbar(im1, ax=axes[0], label='Saliency')
    
    # Right: Saliency map with S_xyz points overlaid
    im2 = axes[1].imshow(sal_frame, cmap='hot', vmin=0, vmax=1, aspect='auto', alpha=0.6)
    scatter = axes[1].scatter(j_coords, i_coords, c=weights, cmap='coolwarm', 
                              s=weights*500, alpha=0.9, edgecolors='black', linewidths=1.5)
    axes[1].set_title(f'Saliency Map + Top-{points.shape[0]} S_xyz Points', 
                      fontsize=14, fontweight='bold')
    plt.colorbar(im2, ax=axes[1], label='Saliency (background)')
    plt.colorbar(scatter, ax=axes[1], label='S_xyz Weight', location='right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  ✓ Saved to: {save_path}")
    else:
        plt.show()


def show_statistics(saliency_path):
    """Print comprehensive statistics about a saliency file."""
    print(f"\n{'='*70}")
    print(f"Statistics: {os.path.basename(saliency_path)}")
    print(f"{'='*70}")
    
    saliency = torch.load(saliency_path, map_location='cpu', weights_only=True)
    num_frames, H, W = saliency.shape
    
    print(f"\nBasic Info:")
    print(f"  Total frames: {num_frames}")
    print(f"  Resolution: {H} × {W}")
    print(f"  Total pixels per frame: {H * W}")
    print(f"  Data type: {saliency.dtype}")
    
    print(f"\nValue Statistics (all frames):")
    print(f"  Min: {saliency.min():.6f}")
    print(f"  Max: {saliency.max():.6f}")
    print(f"  Mean: {saliency.mean():.6f}")
    print(f"  Std: {saliency.std():.6f}")
    
    print(f"\nPer-Frame Statistics:")
    frame_means = saliency.mean(dim=(1, 2))
    frame_maxs = saliency.max(dim=1)[0].max(dim=1)[0]
    print(f"  Mean saliency per frame: min={frame_means.min():.4f}, "
          f"max={frame_means.max():.4f}, avg={frame_means.mean():.4f}")
    print(f"  Max saliency per frame: min={frame_maxs.min():.4f}, "
          f"max={frame_maxs.max():.4f}, avg={frame_maxs.mean():.4f}")
    
    # Find most/least salient frames
    most_salient_frame = frame_means.argmax().item()
    least_salient_frame = frame_means.argmin().item()
    print(f"\n  Most salient frame: {most_salient_frame} (mean={frame_means[most_salient_frame]:.4f})")
    print(f"  Least salient frame: {least_salient_frame} (mean={frame_means[least_salient_frame]:.4f})")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Visualize PAVER saliency maps and S_xyz files',
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    parser.add_argument('--saliency', type=str, default=None,
                        help='Path to *_saliency.pt file')
    parser.add_argument('--salxyz', type=str, default=None,
                        help='Path to *_salxyz.pt file')
    parser.add_argument('--frame', type=int, default=0,
                        help='Frame index to visualize (default: 0)')
    parser.add_argument('--compare', action='store_true',
                        help='Compare saliency map with S_xyz points')
    parser.add_argument('--stats', action='store_true',
                        help='Show statistics only (no plots)')
    parser.add_argument('--save', type=str, default=None,
                        help='Save plot to this path instead of showing')
    
    args = parser.parse_args()
    
    if args.stats and args.saliency:
        show_statistics(args.saliency)
    
    elif args.compare:
        if args.saliency and args.salxyz:
            compare_saliency_and_salxyz(args.saliency, args.salxyz, args.frame, args.save)
        else:
            print("ERROR: --compare requires both --saliency and --salxyz")
    
    elif args.saliency:
        visualize_saliency_map(args.saliency, args.frame, args.save)
    
    elif args.salxyz:
        visualize_salxyz_3d(args.salxyz, args.frame, args.save)
    
    else:
        parser.print_help()
        print("\nExamples:")
        print("  python visualize_pt_files.py --saliency qual/video_saliency.pt --frame 0")
        print("  python visualize_pt_files.py --salxyz salxyz/video_salxyz.pt --frame 0")
        print("  python visualize_pt_files.py --compare --saliency ... --salxyz ... --frame 0")
        print("  python visualize_pt_files.py --saliency ... --stats")