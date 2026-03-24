#!/usr/bin/env python3
"""
Script to download Wu_MMSys_17 videos from Dropbox links in videoMeta.csv
and organize them for PAVER dataset structure.
"""

import os
import csv
import requests
import urllib.parse
from pathlib import Path
from tqdm import tqdm

def download_from_dropbox(url, output_path):
    """
    Download a file from Dropbox link.
    Dropbox links need ?dl=1 instead of ?dl=0 for direct download.
    """
    # Convert dl=0 to dl=1 for direct download
    if '?dl=0' in url:
        url = url.replace('?dl=0', '?dl=1')
    elif '?dl=' not in url:
        url = url + '?dl=1'
    
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(output_path, 'wb') as f, tqdm(
            desc=output_path.name,
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
        
        return True
    except Exception as e:
        print(f"Error downloading {url}: {e}")
        return False

def setup_wu_dataset_structure(base_dir, experiment_num=None):
    """
    Set up directory structure and download videos for Wu_MMSys_17 dataset.
    Handles both Experiment_1 and Experiment_2.
    
    Structure:
    data/
    └── wu_mmsys_17/
        ├── data/
        │   ├── train/
        │   └── test/
        ├── train.txt
        └── test.txt
    """
    base_path = Path(base_dir)
    data_path = base_path / 'data' / 'wu_mmsys_17'
    train_path = data_path / 'data' / 'train'
    test_path = data_path / 'data' / 'test'
    
    # Create directories
    train_path.mkdir(parents=True, exist_ok=True)
    test_path.mkdir(parents=True, exist_ok=True)
    
    # Determine which experiments to process
    if experiment_num is None:
        # Process both experiments
        experiments = [1, 2]
    else:
        experiments = [experiment_num]
    
    all_downloaded_videos = []
    all_failed_videos = []
    
    for exp_num in experiments:
        video_meta_csv = base_path / 'vr-dataset' / 'Formated_Data' / f'Experiment_{exp_num}' / 'videoMeta.csv'
        
        if not video_meta_csv.exists():
            print(f"Warning: {video_meta_csv} not found, skipping Experiment_{exp_num}")
            continue
        
        print(f"\n{'='*60}")
        print(f"Processing Experiment_{exp_num}")
        print(f"{'='*60}")
        
        # Read video metadata
        videos = []
        with open(video_meta_csv, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                videos.append(row)
        
        print(f"Found {len(videos)} videos in Experiment_{exp_num}")
        
        # Download videos
        downloaded_videos = []
        failed_videos = []
        
        for video in tqdm(videos, desc=f"Downloading Experiment_{exp_num} videos"):
            video_no = int(video['VideoNo'])  # Convert to integer
            dropbox_link = video['DropboxLink']
            content = video['Content'].replace(' ', '_').replace('/', '_')
            
            # Create filename: exp{exp_num}_video_{VideoNo}_{Content}.mp4
            # This ensures videos from different experiments don't overwrite each other
            filename = f"exp{exp_num}_video_{video_no:02d}_{content}.mp4"
            
            # For now, put all videos in train (you can split later)
            output_path = train_path / filename
            
            # Skip if already downloaded
            if output_path.exists():
                print(f"Skipping {filename} (already exists)")
                downloaded_videos.append(filename)
                all_downloaded_videos.append(filename)
                continue
            
            print(f"\nDownloading Experiment_{exp_num} video {video_no}: {content}")
            if download_from_dropbox(dropbox_link, output_path):
                downloaded_videos.append(filename)
                all_downloaded_videos.append(filename)
                print(f"✓ Successfully downloaded {filename}")
            else:
                failed_videos.append((exp_num, video_no, content, filename))
                all_failed_videos.append((exp_num, video_no, content, filename))
                print(f"✗ Failed to download {filename}")
        
        print(f"\nExperiment_{exp_num} Summary:")
        print(f"  Successfully downloaded: {len(downloaded_videos)} videos")
        print(f"  Failed: {len(failed_videos)} videos")
    
    # Create train.txt and test.txt files
    # Split: use first 70% for train, last 30% for test
    total_videos = len(all_downloaded_videos)
    split_idx = int(total_videos * 0.7)
    
    train_videos = all_downloaded_videos[:split_idx]
    test_videos = all_downloaded_videos[split_idx:]
    
    train_txt = data_path / 'train.txt'
    test_txt = data_path / 'test.txt'
    
    with open(train_txt, 'w') as f:
        for vid in train_videos:
            f.write(f"{Path(vid).stem}\n")
    
    with open(test_txt, 'w') as f:
        for vid in test_videos:
            f.write(f"{Path(vid).stem}\n")
    
    print(f"\n{'='*60}")
    print(f"Overall Download Summary:")
    print(f"  Total successfully downloaded: {len(all_downloaded_videos)} videos")
    print(f"  Total failed: {len(all_failed_videos)} videos")
    print(f"  Train videos: {len(train_videos)}")
    print(f"  Test videos: {len(test_videos)}")
    print(f"\nDataset structure created at: {data_path}")
    print(f"{'='*60}")
    
    if all_failed_videos:
        print("\nFailed videos:")
        for exp_num, video_no, content, filename in all_failed_videos:
            print(f"  Experiment_{exp_num} Video {video_no}: {content} ({filename})")
    
    return data_path

if __name__ == "__main__":
    import sys
    
    # Paths
    base_dir = "/media/user/HDD3/Shini/STAR_VP"
    experiment_num = None  # None means process both experiments
    
    if len(sys.argv) > 1:
        base_dir = sys.argv[1]
    if len(sys.argv) > 2:
        experiment_num = int(sys.argv[2])  # 1 or 2 to process specific experiment
    
    print(f"Base directory: {base_dir}")
    if experiment_num:
        print(f"Processing Experiment_{experiment_num} only")
    else:
        print(f"Processing both Experiment_1 and Experiment_2")
    
    # Check if at least one experiment exists
    exp1_csv = Path(base_dir) / 'vr-dataset' / 'Formated_Data' / 'Experiment_1' / 'videoMeta.csv'
    exp2_csv = Path(base_dir) / 'vr-dataset' / 'Formated_Data' / 'Experiment_2' / 'videoMeta.csv'
    
    if not exp1_csv.exists() and not exp2_csv.exists():
        print(f"Error: No videoMeta.csv files found!")
        print(f"  Expected: {exp1_csv}")
        print(f"  Expected: {exp2_csv}")
        sys.exit(1)
    
    setup_wu_dataset_structure(base_dir, experiment_num)
