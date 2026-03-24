#!/usr/bin/env python
"""
Standalone PAVER demo script that bypasses Sacred configuration.
This script directly processes videos without the Sacred experiment framework.

Usage:
    python run_demo.py <video_path> [--skip-features] [--skip-saliency]
    
Example:
    python run_demo.py ../data/wu_mmsys_17/data/test/exp2_video_04_Female_Basketball_Match.mp4
"""

import os
import sys
import gc
import argparse
import ffmpeg

import torch
import numpy as np
import imageio
from tqdm import tqdm
from pathlib import Path

# Add code directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from munch import Munch
import jstyleson


def load_config():
    """Load configuration from JSON files."""
    code_dir = Path(__file__).parent.resolve()  # /PAVER/code
    root = code_dir.parent  # /PAVER
    
    # Load model config
    model_json = jstyleson.load(open(code_dir / 'configs/model/paver.json'))
    
    # Load extractor config  
    extractor_json = jstyleson.load(open(code_dir / 'configs/extractor/deformvit.json'))
    
    # Merge model_config from both files
    model_config = extractor_json.get('model_config', {})
    model_config.update(model_json.get('model_config', {}))
    
    config = Munch({
        'model_name': model_json.get('model_name', 'FusePAVER'),
        'extractor_name': extractor_json.get('extractor_name', 'InterpDeformViT'),
        'model_config': Munch(model_config),
        'data_path': root / 'data',
        'log_path': root / 'data/log',
        'ckpt_path': root / 'data/log',
        'cache_path': root / 'data/cache',
        'ckpt_name': 'paver_pretrained',
        'num_frame': model_json.get('num_frame', 5),
        'device': 'cuda',
    })
    
    return config


def get_feature_extractor(config):
    """Load the ViT feature extractor."""
    from model.vit import InterpDeformViT
    
    model = InterpDeformViT(config.model_config, config.cache_path)
    return model


def get_paver_model(config):
    """Load the PAVER model."""
    from model.decoder import FusePAVER
    
    model = FusePAVER(config.model_config, config.cache_path)
    return model


def load_checkpoint(model, config):
    """Load pretrained checkpoint."""
    ckpt_path = config.ckpt_path
    ckpt_name = config.ckpt_name
    
    matches = sorted(ckpt_path.glob(f'{ckpt_name}*'))
    if len(matches) == 0:
        raise FileNotFoundError(f"No checkpoint found matching '{ckpt_name}' in {ckpt_path}")
    
    ckpt_file = matches[0]
    print(f"Loading checkpoint: {ckpt_file}")
    
    data = torch.load(ckpt_file, map_location='cpu')
    if isinstance(data, dict) and 'model' in data:
        model.load_state_dict(data['model'])
    else:
        model.load_state_dict(data)
    
    return model


def extract_features(video_path, config, output_dir):
    """Extract ViT features from video frames."""
    
    # Get video info with error handling
    try:
        probe = ffmpeg.probe(video_path)
    except ffmpeg.Error as e:
        error_msg = e.stderr.decode() if e.stderr else str(e)
        if 'moov atom not found' in error_msg or 'Invalid data' in error_msg:
            raise ValueError(f"Video file is corrupted or incomplete: {video_path}. Error: {error_msg[:200]}")
        else:
            raise RuntimeError(f"Failed to probe video {video_path}: {error_msg[:200]}")
    
    video_stream = next((s for s in probe['streams'] if s['codec_type'] == 'video'), None)
    if video_stream is None:
        raise ValueError(f"No video stream found in file: {video_path}")
    
    input_res = config.model_config.get('input_resolution', 224)
    width = input_res * 2
    height = input_res
    
    # Get FPS
    fps_str = video_stream.get('r_frame_rate', '30/1')
    if '/' in fps_str:
        fps = float(fps_str.split('/')[0]) / float(fps_str.split('/')[1])
    else:
        fps = float(fps_str)
    
    print(f"Loading and resizing video to {width}x{height}...")
    cmd = ffmpeg.input(video_path).filter('scale', width, height)
    out, _ = (
        cmd.output('pipe:', format='rawvideo', pix_fmt='rgb24')
           .run(capture_stdout=True, quiet=True)
    )
    video = np.frombuffer(out, np.uint8)
    video = video.reshape([-1, height, width, 3])
    total_frames = video.shape[0]
    print(f"Loaded {total_frames} frames")
    
    # Convert to tensor
    video = torch.from_numpy(video.astype('float32')).permute(0, 3, 1, 2)
    video = ((video / 255.) - 0.5) / 0.5  # Google inception mean & std
    
    # Load feature extractor
    print("Loading ViT feature extractor...")
    feature_extractor = get_feature_extractor(config)
    feature_extractor = feature_extractor.cuda()
    feature_extractor.eval()
    
    all_encoded_feat = []
    num_frame = config.num_frame
    num_chunks = (total_frames + num_frame - 1) // num_frame
    
    print(f"Extracting features for {total_frames} frames in {num_chunks} chunks...")
    
    with torch.no_grad():
        for i in tqdm(range(0, total_frames, num_frame), desc="Feature extraction"):
            end_idx = min(i + num_frame, total_frames)
            video_chunk = video[i:end_idx].cuda()
            
            # Pad if needed
            if video_chunk.size(0) < num_frame:
                padding = torch.zeros(num_frame - video_chunk.size(0), 
                                     video_chunk.size(1), 
                                     video_chunk.size(2), 
                                     video_chunk.size(3)).cuda()
                video_chunk = torch.cat([video_chunk, padding], dim=0)
            
            encoded_feat_chunk = feature_extractor(video_chunk)
            
            # Keep only actual frames
            actual_frames = end_idx - i
            all_encoded_feat.append(encoded_feat_chunk[:actual_frames].cpu())
            
            # Clear GPU
            del video_chunk, encoded_feat_chunk
            torch.cuda.empty_cache()
    
    del feature_extractor, video
    gc.collect()
    torch.cuda.empty_cache()
    
    encoded_feat = torch.cat(all_encoded_feat, dim=0)
    print(f"Extracted features shape: {encoded_feat.shape}")
    
    return encoded_feat, fps


def run_inference(encoded_feat, config, output_dir, video_id):
    """Run PAVER inference to generate saliency maps."""
    
    print("Loading PAVER model...")
    model = get_paver_model(config)
    model = load_checkpoint(model, config)
    model = model.cuda()
    model.eval()
    
    num_frame = config.num_frame
    total_frames = encoded_feat.size(0)
    num_chunks = (total_frames + num_frame - 1) // num_frame
    
    all_heatmaps = []
    checkpoint_file = output_dir / f'{video_id}_inference_ckpt.pt'
    checkpoint_interval = 100
    start_chunk = 0
    
    # Resume from checkpoint if exists
    if checkpoint_file.exists():
        try:
            ckpt = torch.load(checkpoint_file, map_location='cpu')
            all_heatmaps = ckpt['heatmaps']
            start_chunk = ckpt['last_chunk'] + 1
            print(f"Resuming from chunk {start_chunk}/{num_chunks}")
        except Exception as e:
            print(f"Could not load checkpoint: {e}")
            start_chunk = 0
            all_heatmaps = []
    
    print(f"Running inference ({num_chunks} chunks)...")
    
    with torch.no_grad():
        for chunk_idx in tqdm(range(start_chunk, num_chunks), desc="Inference", initial=start_chunk, total=num_chunks):
            i = chunk_idx * num_frame
            end_idx = min(i + num_frame, total_frames)
            
            feat = encoded_feat[i:end_idx].cuda()
            actual = feat.size(0)
            
            # Pad if needed
            if feat.size(0) < num_frame:
                pad = torch.zeros(num_frame - feat.size(0), feat.size(1), feat.size(2)).cuda()
                feat = torch.cat([feat, pad], dim=0)
            
            result = model({
                'frame': feat[:, 1:].unsqueeze(0),
                'cls': feat[:, 0].unsqueeze(0)
            }, {
                'mask': torch.ones(1, num_frame).cuda()
            })
            
            heatmap = model.compute_heatmap(result['output'].contiguous())
            all_heatmaps.append(heatmap[0][:actual].cpu())
            
            del feat, result, heatmap
            torch.cuda.empty_cache()
            
            # Save checkpoint periodically
            if (chunk_idx + 1) % checkpoint_interval == 0:
                torch.save({'heatmaps': all_heatmaps, 'last_chunk': chunk_idx}, checkpoint_file)
                tqdm.write(f"✓ Checkpoint saved at chunk {chunk_idx + 1}/{num_chunks}")
    
    # Cleanup checkpoint
    if checkpoint_file.exists():
        checkpoint_file.unlink()
    
    del model
    gc.collect()
    torch.cuda.empty_cache()
    
    return torch.cat(all_heatmaps, dim=0)


def create_visualization(heatmaps, output_path, fps):
    """Create visualization video."""
    from metrics.wild360 import visualize_heatmap
    
    total = heatmaps.size(0)
    batch_size = 200
    
    print(f"Creating visualization ({total} frames)...")
    
    vis_list = []
    for j in tqdm(range(0, total, batch_size), desc="Visualization"):
        end_j = min(j + batch_size, total)
        batch = torch.cat([
            visualize_heatmap(heatmaps[k], overlay=False).unsqueeze(0)
            for k in range(j, end_j)
        ], dim=0)
        vis_list.append(batch)
    
    vis = torch.cat(vis_list, dim=0)
    vis_np = vis.permute(0, 2, 3, 1).cpu().numpy()
    vis_np = np.clip(vis_np * 255.0, 0, 255).astype(np.uint8)
    
    print(f"Saving video: {output_path}")
    imageio.mimwrite(str(output_path), vis_np, fps=fps, codec='libx264', quality=8)
    print(f"✓ Video saved!")


def main():
    parser = argparse.ArgumentParser(description='PAVER Demo - Generate saliency maps for 360° videos')
    parser.add_argument('video', help='Path to input video')
    parser.add_argument('--skip-features', action='store_true', help='Skip feature extraction (use existing)')
    parser.add_argument('--skip-saliency', action='store_true', help='Skip saliency generation (use existing)')
    parser.add_argument('--output-dir', default='./qual', help='Output directory')
    args = parser.parse_args()
    
    video_path = Path(args.video).resolve()
    if not video_path.exists():
        print(f"Error: Video not found: {video_path}")
        sys.exit(1)
    
    video_id = video_path.stem
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    feature_file = output_dir / f'{video_id}_feat.pt'
    saliency_file = output_dir / f'{video_id}_saliency.pt'
    output_video = output_dir / f'{video_id}_out.mp4'
    
    print(f"\n{'='*60}")
    print(f"PAVER Demo - Processing: {video_id}")
    print(f"{'='*60}\n")
    
    # Load config
    config = load_config()
    print(f"Model: {config.model_name}")
    print(f"Feature extractor: {config.extractor_name}")
    print(f"Checkpoint: {config.ckpt_name}")
    print(f"Frames per chunk: {config.num_frame}")
    
    # Phase 1: Feature extraction
    if feature_file.exists():
        print(f"\n✓ Found existing features: {feature_file}")
        print("  Loading features (this may take a moment)...")
        encoded_feat = torch.load(feature_file, map_location='cpu')
        
        # Get FPS from video
        probe = ffmpeg.probe(str(video_path))
        video_stream = next((s for s in probe['streams'] if s['codec_type'] == 'video'), None)
        fps_str = video_stream.get('r_frame_rate', '30/1')
        fps = eval(fps_str) if '/' in fps_str else float(fps_str)
        
        print(f"  Loaded {encoded_feat.size(0)} frame features, shape: {encoded_feat.shape}")
    else:
        print("\n--- Phase 1: Feature Extraction ---")
        encoded_feat, fps = extract_features(str(video_path), config, output_dir)
        print(f"Saving features to {feature_file}...")
        torch.save(encoded_feat, feature_file)
        print("✓ Features saved")
    
    gc.collect()
    torch.cuda.empty_cache()
    
    # Phase 2: Inference
    if saliency_file.exists() and not args.skip_saliency:
        print(f"\n✓ Found existing saliency maps: {saliency_file}")
        print("  Loading...")
        heatmaps = torch.load(saliency_file, map_location='cpu')
        print(f"  Loaded {heatmaps.size(0)} saliency maps")
    else:
        print("\n--- Phase 2: Saliency Inference ---")
        heatmaps = run_inference(encoded_feat, config, output_dir, video_id)
        print(f"Saving saliency maps to {saliency_file}...")
        torch.save(heatmaps, saliency_file)
        print("✓ Saliency maps saved")
    
    print(f"\nSaliency maps: shape={heatmaps.shape}, range=[{heatmaps.min():.4f}, {heatmaps.max():.4f}]")
    
    del encoded_feat
    gc.collect()
    torch.cuda.empty_cache()
    
    # Phase 3: Visualization
    print("\n--- Phase 3: Visualization ---")
    create_visualization(heatmaps, output_video, fps)
    
    print(f"\n{'='*60}")
    print("✓ COMPLETE!")
    print(f"{'='*60}")
    print(f"  Saliency tensors: {saliency_file}")
    print(f"  Output video: {output_video}")
    print(f"  Total frames: {heatmaps.size(0)}")
    print(f"  Duration: {heatmaps.size(0) / fps:.2f} seconds")


if __name__ == '__main__':
    main()
