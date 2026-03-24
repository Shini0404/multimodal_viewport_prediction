#!/usr/bin/env python
"""
Batch process all Wu_MMSys_17 videos through PAVER to generate saliency maps.

This script processes all videos in the train and test directories,
generating saliency maps for each one.

Usage:
    python process_all_videos.py [--data-dir DATA_DIR] [--output-dir OUTPUT_DIR]
    
Example:
    python process_all_videos.py
    python process_all_videos.py --data-dir ../data/wu_mmsys_17/data --output-dir ./qual
"""

import os
import sys
import gc
import time
import argparse
from pathlib import Path
from datetime import datetime, timedelta

# Add code directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

# Import from run_demo
from run_demo import (
    load_config, 
    get_paver_model, 
    load_checkpoint,
    extract_features,
    run_inference,
    create_visualization
)


def format_time(seconds):
    """Format seconds into human readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}m"
    else:
        return f"{seconds/3600:.1f}h"


def validate_video_file(video_path):
    """Validate that a video file is not corrupted."""
    import ffmpeg
    try:
        probe = ffmpeg.probe(str(video_path))
        video_stream = next((s for s in probe['streams'] if s['codec_type'] == 'video'), None)
        if video_stream is None:
            return False, "No video stream found"
        return True, None
    except ffmpeg.Error as e:
        error_msg = e.stderr.decode() if e.stderr else str(e)
        if 'moov atom not found' in error_msg or 'Invalid data' in error_msg:
            return False, "Corrupted or incomplete file"
        return False, f"FFmpeg error: {error_msg[:100]}"
    except Exception as e:
        return False, f"Validation error: {str(e)[:100]}"


def get_video_list(data_dir, experiment_filter=None):
    """
    Get list of video files in train and test directories.
    
    Args:
        data_dir: Directory containing train/test folders
        experiment_filter: If 'exp1' or 'exp2', only include videos from that experiment.
                          If None, include all videos.
    """
    videos = []
    
    print("Validating video files...")
    for split in ['train', 'test']:
        split_dir = data_dir / split
        if split_dir.exists():
            for video_file in sorted(split_dir.glob('*.mp4')):
                # Filter by experiment if specified
                if experiment_filter:
                    video_name = video_file.stem
                    if experiment_filter == 'exp1' and not video_name.startswith('exp1_'):
                        continue
                    elif experiment_filter == 'exp2' and not video_name.startswith('exp2_'):
                        continue
                
                is_valid, error = validate_video_file(video_file)
                if is_valid:
                    videos.append({
                        'path': video_file,
                        'split': split,
                        'name': video_file.stem
                    })
                else:
                    print(f"  ⚠ Skipping corrupted file: {video_file.name} ({error})")
    
    return videos


def process_video(video_info, config, output_dir):
    """Process a single video through the PAVER pipeline."""
    video_path = video_info['path']
    video_id = video_info['name']
    split = video_info['split']
    
    feature_file = output_dir / f'{video_id}_feat.pt'
    saliency_file = output_dir / f'{video_id}_saliency.pt'
    output_video = output_dir / f'{video_id}_out.mp4'
    
    print(f"\n{'='*60}")
    print(f"Processing: {video_id}")
    print(f"Split: {split}")
    print(f"Path: {video_path}")
    print(f"{'='*60}")
    
    import ffmpeg
    
    # Validate video file first
    try:
        probe = ffmpeg.probe(str(video_path))
    except ffmpeg.Error as e:
        error_msg = e.stderr.decode() if e.stderr else str(e)
        if 'moov atom not found' in error_msg or 'Invalid data' in error_msg:
            print(f"\n❌ ERROR: Video file is corrupted or incomplete!")
            print(f"   File: {video_path}")
            print(f"   Error: {error_msg[:200]}")
            print(f"   This video will be skipped.")
            return {
                'video_id': video_id,
                'split': split,
                'success': False,
                'error': f'Corrupted video file: {error_msg[:100]}'
            }
        else:
            raise
    
    video_stream = next((s for s in probe['streams'] if s['codec_type'] == 'video'), None)
    if video_stream is None:
        print(f"\n❌ ERROR: No video stream found in file!")
        print(f"   File: {video_path}")
        return {
            'video_id': video_id,
            'split': split,
            'success': False,
            'error': 'No video stream found'
        }
    
    fps_str = video_stream.get('r_frame_rate', '30/1')
    fps = eval(fps_str) if '/' in fps_str else float(fps_str)
    
    # Phase 1: Feature extraction
    if feature_file.exists():
        print(f"\n✓ Found existing features: {feature_file.name}")
        print("  Loading features...")
        encoded_feat = torch.load(feature_file, map_location='cpu')
        print(f"  Loaded {encoded_feat.size(0)} frames, shape: {encoded_feat.shape}")
    else:
        print("\n--- Phase 1: Feature Extraction ---")
        start_time = time.time()
        try:
            encoded_feat, fps = extract_features(str(video_path), config, output_dir)
            print(f"Saving features to {feature_file.name}...")
            torch.save(encoded_feat, feature_file)
            print(f"✓ Features saved ({format_time(time.time() - start_time)})")
        except Exception as e:
            error_msg = str(e)
            print(f"\n❌ ERROR during feature extraction: {error_msg}")
            import traceback
            traceback.print_exc()
            return {
                'video_id': video_id,
                'split': split,
                'success': False,
                'error': f'Feature extraction failed: {error_msg[:200]}'
            }
    
    gc.collect()
    torch.cuda.empty_cache()
    
    # Phase 2: Inference
    if saliency_file.exists():
        print(f"\n✓ Found existing saliency maps: {saliency_file.name}")
        print("  Loading...")
        heatmaps = torch.load(saliency_file, map_location='cpu')
        print(f"  Loaded {heatmaps.size(0)} saliency maps")
    else:
        print("\n--- Phase 2: Saliency Inference ---")
        start_time = time.time()
        heatmaps = run_inference(encoded_feat, config, output_dir, video_id)
        print(f"Saving saliency maps to {saliency_file.name}...")
        torch.save(heatmaps, saliency_file)
        print(f"✓ Saliency maps saved ({format_time(time.time() - start_time)})")
    
    del encoded_feat
    gc.collect()
    torch.cuda.empty_cache()
    
    # Phase 3: Visualization
    if output_video.exists():
        print(f"\n✓ Output video already exists: {output_video.name}")
    else:
        print("\n--- Phase 3: Visualization ---")
        start_time = time.time()
        create_visualization(heatmaps, output_video, fps)
        print(f"✓ Video saved ({format_time(time.time() - start_time)})")
    
    del heatmaps
    gc.collect()
    torch.cuda.empty_cache()
    
    return {
        'video_id': video_id,
        'split': split,
        'feature_file': feature_file,
        'saliency_file': saliency_file,
        'output_video': output_video,
        'success': True
    }


def main():
    parser = argparse.ArgumentParser(description='Batch process all videos through PAVER')
    parser.add_argument('--data-dir', default='../data/wu_mmsys_17/data', 
                        help='Directory containing train/test video folders')
    parser.add_argument('--output-dir', default='./qual', 
                        help='Output directory for features, saliency maps, and videos')
    parser.add_argument('--start-from', type=int, default=0,
                        help='Start from video index (0-based, for resuming)')
    parser.add_argument('--experiment', choices=['exp1', 'exp2'], default=None,
                        help='Process only videos from specified experiment (exp1 or exp2). Default: all videos')
    args = parser.parse_args()
    
    # Setup paths
    code_dir = Path(__file__).parent.resolve()
    data_dir = (code_dir / args.data_dir).resolve()
    output_dir = (code_dir / args.output_dir).resolve()
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'#'*60}")
    print(f"# PAVER Batch Processing")
    print(f"# Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#'*60}")
    print(f"\nData directory: {data_dir}")
    print(f"Output directory: {output_dir}")
    
    # Get videos (filtered by experiment if specified)
    if args.experiment:
        print(f"\nFiltering: Processing only {args.experiment} videos")
    videos = get_video_list(data_dir, experiment_filter=args.experiment)
    
    if not videos:
        print(f"\nError: No videos found in {data_dir}")
        print("Expected structure: {data_dir}/train/*.mp4 and {data_dir}/test/*.mp4")
        sys.exit(1)
    
    print(f"\nFound {len(videos)} videos:")
    for i, v in enumerate(videos):
        status = "✓" if (output_dir / f"{v['name']}_saliency.pt").exists() else " "
        print(f"  [{status}] {i:2d}. [{v['split']:5s}] {v['name']}")
    
    # Load config once
    print("\nLoading configuration...")
    config = load_config()
    print(f"  Model: {config.model_name}")
    print(f"  Checkpoint: {config.ckpt_name}")
    
    # Process videos
    start_idx = args.start_from
    total_videos = len(videos)
    results = []
    
    print(f"\n{'='*60}")
    print(f"Starting processing from video {start_idx}/{total_videos}")
    print(f"{'='*60}")
    
    overall_start = time.time()
    
    for i, video_info in enumerate(videos[start_idx:], start=start_idx):
        video_start = time.time()
        
        print(f"\n\n{'#'*60}")
        print(f"# Video {i+1}/{total_videos}: {video_info['name']}")
        print(f"{'#'*60}")
        
        try:
            result = process_video(video_info, config, output_dir)
            results.append(result)
            
            elapsed = time.time() - video_start
            total_elapsed = time.time() - overall_start
            remaining_videos = total_videos - i - 1
            
            if remaining_videos > 0:
                avg_time = total_elapsed / (i - start_idx + 1)
                eta = avg_time * remaining_videos
                print(f"\n⏱ Video completed in {format_time(elapsed)}")
                print(f"  Total elapsed: {format_time(total_elapsed)}")
                print(f"  Estimated remaining: {format_time(eta)} ({remaining_videos} videos)")
            
        except Exception as e:
            print(f"\n❌ ERROR processing {video_info['name']}: {e}")
            import traceback
            traceback.print_exc()
            results.append({
                'video_id': video_info['name'],
                'split': video_info['split'],
                'success': False,
                'error': str(e)
            })
    
    # Summary
    total_time = time.time() - overall_start
    successful = sum(1 for r in results if r.get('success', False))
    failed = len(results) - successful
    
    print(f"\n\n{'#'*60}")
    print(f"# BATCH PROCESSING COMPLETE")
    print(f"# Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#'*60}")
    print(f"\nTotal time: {format_time(total_time)}")
    print(f"Videos processed: {len(results)}")
    print(f"  ✓ Successful: {successful}")
    print(f"  ✗ Failed: {failed}")
    
    if failed > 0:
        print("\nFailed videos:")
        for r in results:
            if not r.get('success', False):
                print(f"  - {r['video_id']}: {r.get('error', 'Unknown error')}")
    
    print(f"\nOutput files saved to: {output_dir}")
    print("\nGenerated files:")
    print("  - *_feat.pt      : ViT features")
    print("  - *_saliency.pt  : Raw saliency maps (for STAR-VP)")
    print("  - *_out.mp4      : Visualization videos")


if __name__ == '__main__':
    main()
