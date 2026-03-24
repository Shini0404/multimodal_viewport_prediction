import multiprocessing as mp
import os
import gc
import ffmpeg

import torch
import torchvision
import numpy as np
import imageio
from tqdm import tqdm
from munch import Munch

from exp import ex
from ckpt import load_ckpt
from model import get_extractor
from optimizer import get_optimizer
from utils import prepare_batch, get_all

from metrics.log import Logger, Metric
from metrics.wild360 import calc_score, visualize_heatmap, get_gt_heatmap


@ex.capture()
def demo(log_path, config_dir, max_epoch, lr, clip_length, num_workers,
            display_config, num_frame, eval_start_epoch, save_model,
            input_video, model_config, input_format):
    """
    Optimized demo for processing 360° videos with PAVER.
    Key optimizations:
    - Skip feature extraction if features already exist
    - Larger batch sizes for inference (GPU has 24GB)
    - Proper CUDA synchronization
    - Better memory management
    """
    
    # CRITICAL FIX: Define iid at the start (was used before defined)
    iid = input_video.split('/')[-1][:-4]
    print(f"\n{'='*60}")
    print(f"Processing video: {iid}")
    print(f"{'='*60}\n")
    
    model_config = Munch(model_config)
    display_config = Munch(display_config)
    
    # Create output directory
    os.makedirs('./qual', exist_ok=True)
    
    # Check if features already exist
    feature_file = f'./qual/{iid}_feat.pt'
    saliency_file = f'./qual/{iid}_saliency.pt'
    output_video = f'./qual/{iid}_out.mp4'
    
    # ============================================================
    # PHASE 1: Feature Extraction (skip if already done)
    # ============================================================
    if os.path.exists(feature_file):
        print(f"✓ Found existing features: {feature_file}")
        print(f"  Loading features (this may take a moment for large files)...")
        encoded_feat = torch.load(feature_file, map_location='cpu')
        total_frames = encoded_feat.size(0)
        print(f"  Loaded {total_frames} frame features, shape: {encoded_feat.shape}")
        
        # Get FPS from video for output
        probe = ffmpeg.probe(input_video)
        video_stream = next((stream for stream in probe['streams'] 
                             if stream['codec_type'] == 'video'), None)
        fps_str = video_stream.get('r_frame_rate', '30/1')
        if '/' in fps_str:
            fps = float(fps_str.split('/')[0]) / float(fps_str.split('/')[1])
        else:
            fps = float(fps_str)
    else:
        print("No existing features found. Starting feature extraction...")
        encoded_feat, fps, total_frames = extract_features(
            input_video, iid, model_config, num_frame
        )
        # Save features
        print(f"Saving features to {feature_file}...")
        torch.save(encoded_feat, feature_file)
        print(f"✓ Features saved")
    
    # Force garbage collection before inference
    gc.collect()
    torch.cuda.empty_cache()
    
    # ============================================================
    # PHASE 2: Inference (generate saliency maps)
    # ============================================================
    if os.path.exists(saliency_file):
        print(f"\n✓ Found existing saliency maps: {saliency_file}")
        all_heatmaps = torch.load(saliency_file, map_location='cpu')
        print(f"  Loaded {all_heatmaps.size(0)} saliency maps")
    else:
        print(f"\n{'='*60}")
        print("PHASE 2: Running inference...")
        print(f"{'='*60}")
        
        all_heatmaps = run_inference(encoded_feat, num_frame, iid)
        
        # Save saliency maps
        print(f"\nSaving saliency maps to {saliency_file}...")
        torch.save(all_heatmaps, saliency_file)
        print(f"✓ Saved raw saliency tensors: {saliency_file}")
    
    print(f"  - Shape: {all_heatmaps.shape}")
    print(f"  - Dtype: {all_heatmaps.dtype}")
    print(f"  - Value range: [{all_heatmaps.min():.4f}, {all_heatmaps.max():.4f}]")
    
    # Free memory before visualization
    del encoded_feat
    gc.collect()
    torch.cuda.empty_cache()
    
    # ============================================================
    # PHASE 3: Visualization (create output video)
    # ============================================================
    print(f"\n{'='*60}")
    print("PHASE 3: Creating visualization video...")
    print(f"{'='*60}")
    
    create_visualization(all_heatmaps, output_video, fps)
    
    print(f"\n{'='*60}")
    print("✓ COMPLETE!")
    print(f"{'='*60}")
    print(f"  - Saliency tensors: {saliency_file}")
    print(f"  - Output video: {output_video}")
    print(f"  - Total frames: {all_heatmaps.size(0)}")
    print(f"  - FPS: {fps:.2f}")
    print(f"  - Duration: {all_heatmaps.size(0) / fps:.2f} seconds")
    
    return 0


def extract_features(input_video, iid, model_config, num_frame):
    """Extract ViT features from video frames."""

    probe = ffmpeg.probe(input_video)
    video_stream = next((stream for stream in probe['streams'] 
                         if stream['codec_type'] == 'video'), None)

    width = model_config.input_resolution * 2
    height = model_config.input_resolution

    # Get FPS
    fps_str = video_stream.get('r_frame_rate', '30/1')
    if '/' in fps_str:
        fps = float(fps_str.split('/')[0]) / float(fps_str.split('/')[1])
    else:
        fps = float(fps_str)
    
    print(f"Loading and resizing video to {width}x{height}...")
    cmd = ffmpeg.input(input_video).filter('scale', width, height)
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
    feature_extractor = get_extractor()
    feature_extractor = feature_extractor.cuda()
    feature_extractor.eval()

    all_encoded_feat = []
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
    
    return encoded_feat, fps, total_frames


def run_inference(encoded_feat, num_frame, iid):
    """Run PAVER model inference to generate saliency maps."""
    
    # Load model
    print("Loading PAVER model...")
    dataloaders, model = get_all(modes=[])
    model = load_ckpt(model)
    model.eval()
    model.cuda()
    
    total_frames = encoded_feat.size(0)
    num_chunks = (total_frames + num_frame - 1) // num_frame
    
    all_heatmaps = []
    
    # Checkpoint for long videos
    checkpoint_file = f'./qual/{iid}_inference_checkpoint.pt'
    checkpoint_interval = 200
    start_chunk = 0
    
    # Try to resume from checkpoint
    if os.path.exists(checkpoint_file):
        try:
            ckpt = torch.load(checkpoint_file, map_location='cpu')
            all_heatmaps = ckpt['heatmaps']
            start_chunk = ckpt['last_chunk'] + 1
            print(f"Resuming inference from chunk {start_chunk}/{num_chunks}")
        except Exception as e:
            print(f"Could not load checkpoint: {e}")
            start_chunk = 0
            all_heatmaps = []
    
    print(f"Running inference on {total_frames} frames ({num_chunks} chunks)...")
    
    with torch.no_grad():
        for chunk_idx, i in enumerate(tqdm(
            range(start_chunk * num_frame, total_frames, num_frame),
            desc="Inference",
            initial=start_chunk,
            total=num_chunks
        )):
            end_idx = min(i + num_frame, total_frames)
            feat_chunk = encoded_feat[i:end_idx].cuda()
            actual_frames = feat_chunk.size(0)
            
            # Pad if needed
            if feat_chunk.size(0) < num_frame:
                padding = torch.zeros(num_frame - feat_chunk.size(0),
                                     feat_chunk.size(1),
                                     feat_chunk.size(2)).cuda()
                feat_chunk = torch.cat([feat_chunk, padding], dim=0)
            
            result = model({
                'frame': feat_chunk[:, 1:].unsqueeze(0), 
                'cls': feat_chunk[:, 0].unsqueeze(0)
            }, {
                'mask': torch.ones(1, num_frame).cuda()
            })
            
    result['heatmap'] = model.compute_heatmap(result['output'].contiguous())
            
            # Keep only actual frames
            heatmap_chunk = result['heatmap'][0][:actual_frames].cpu()
            all_heatmaps.append(heatmap_chunk)
            
            # Clear GPU
            del feat_chunk, result
            torch.cuda.empty_cache()
            
            # Save checkpoint
            if (chunk_idx + 1) % checkpoint_interval == 0:
                torch.save({
                    'heatmaps': all_heatmaps,
                    'last_chunk': start_chunk + chunk_idx
                }, checkpoint_file)
                print(f"\n✓ Checkpoint saved at chunk {start_chunk + chunk_idx + 1}/{num_chunks}")
    
    # Cleanup checkpoint
    if os.path.exists(checkpoint_file):
        os.remove(checkpoint_file)
    
    del model
    gc.collect()
    torch.cuda.empty_cache()
    
    return torch.cat(all_heatmaps, dim=0)


def create_visualization(all_heatmaps, output_path, fps):
    """Create visualization video from saliency heatmaps."""
    
    total_frames = all_heatmaps.size(0)
    batch_size = 200  # Process 200 frames at a time
    
    print(f"Visualizing {total_frames} frames...")
    
    vis_list = []
    for j in tqdm(range(0, total_frames, batch_size), desc="Visualization"):
        end_j = min(j + batch_size, total_frames)
        batch_vis = torch.cat([
            visualize_heatmap(all_heatmaps[k], overlay=False).unsqueeze(0)
            for k in range(j, end_j)
        ], dim=0)
        vis_list.append(batch_vis)
    
    vis = torch.cat(vis_list, dim=0)
    print(f"Visualization tensor shape: {vis.size()}")
    
    # Convert to numpy and save
    vis_np = vis.permute(0, 2, 3, 1).cpu().numpy()
    vis_np = np.clip(vis_np * 255.0, 0, 255).astype(np.uint8)
    
    print(f"Saving video to {output_path}...")
    imageio.mimwrite(output_path, vis_np, fps=fps, codec='libx264', quality=8)
    print(f"✓ Video saved: {output_path}")
