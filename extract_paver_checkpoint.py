#!/usr/bin/env python3
"""
Script to extract PAVER checkpoint from Sacred archive format to standard .pt format
"""

import sys
import os
sys.path.insert(0, '/media/user/HDD3/Shini/STAR_VP/PAVER/code')

try:
    from sacred import Experiment
    from sacred.observers import FileStorageObserver
    import torch
    import pickle
    
    # Path to the Sacred archive
    archive_path = '/media/user/HDD3/Shini/STAR_VP/paver_ckpt/archive'
    output_path = '/media/user/HDD3/Shini/STAR_VP/PAVER/data/log'
    
    print("Loading Sacred experiment...")
    ex = Experiment('paver')
    ex.observers.append(FileStorageObserver.create(archive_path))
    
    # Find the latest run
    runs = list(ex.observers[0].runs)
    if not runs:
        print("No runs found in archive!")
        sys.exit(1)
    
    latest_run = runs[-1]
    print(f"Found run: {latest_run}")
    
    # Load the checkpoint
    print("Loading checkpoint from Sacred archive...")
    checkpoint_info = latest_run.info
    
    # Try to find model weights
    if 'checkpoint' in checkpoint_info:
        ckpt_path = checkpoint_info['checkpoint']
        print(f"Loading checkpoint from: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    else:
        # Try to load from the data files directly
        print("Attempting to load from archive/data files...")
        # The model weights are likely in archive/data/3 (the largest file)
        data_file = os.path.join(archive_path, 'data', '3')
        if os.path.exists(data_file):
            print(f"Loading from: {data_file}")
            ckpt = torch.load(data_file, map_location='cpu', weights_only=False)
        else:
            print("Could not find checkpoint file!")
            sys.exit(1)
    
    # Convert to PAVER format
    print("Converting to PAVER checkpoint format...")
    if isinstance(ckpt, dict):
        if 'model' in ckpt:
            # Already in correct format
            paver_ckpt = ckpt
        elif 'state_dict' in ckpt:
            # Convert state_dict format
            paver_ckpt = {
                'args': checkpoint_info.get('config', {}),
                'epoch': checkpoint_info.get('epoch', 0),
                'loss': checkpoint_info.get('loss', 0.0),
                'model': ckpt['state_dict']
            }
        else:
            # Assume it's a state_dict directly
            paver_ckpt = {
                'args': checkpoint_info.get('config', {}),
                'epoch': checkpoint_info.get('epoch', 0),
                'loss': checkpoint_info.get('loss', 0.0),
                'model': ckpt
            }
    else:
        # Assume it's a state_dict directly
        paver_ckpt = {
            'args': checkpoint_info.get('config', {}),
            'epoch': checkpoint_info.get('epoch', 0),
            'loss': checkpoint_info.get('loss', 0.0),
            'model': ckpt
        }
    
    # Save in PAVER format
    os.makedirs(output_path, exist_ok=True)
    output_file = os.path.join(output_path, 'paver_pretrained.pt')
    print(f"Saving checkpoint to: {output_file}")
    torch.save(paver_ckpt, output_file)
    print(f"✓ Successfully extracted checkpoint!")
    print(f"  File: {output_file}")
    print(f"  Size: {os.path.getsize(output_file) / (1024*1024):.2f} MB")
    
except ImportError as e:
    print(f"Error: {e}")
    print("\nTrying alternative method: direct extraction...")
    
    # Alternative: try to load directly
    import torch
    import os
    
    archive_path = '/media/user/HDD3/Shini/STAR_VP/paver_ckpt/archive'
    output_path = '/media/user/HDD3/Shini/STAR_VP/PAVER/data/log'
    
    # Try loading the largest data file (likely the model)
    data_file = os.path.join(archive_path, 'data', '3')
    if os.path.exists(data_file):
        print(f"Loading checkpoint directly from: {data_file}")
        try:
            ckpt = torch.load(data_file, map_location='cpu', weights_only=False)
            
            # Save in PAVER format
            os.makedirs(output_path, exist_ok=True)
            output_file = os.path.join(output_path, 'paver_pretrained.pt')
            
            if isinstance(ckpt, dict) and 'model' in ckpt:
                paver_ckpt = ckpt
            elif isinstance(ckpt, dict) and 'state_dict' in ckpt:
                paver_ckpt = {
                    'epoch': 0,
                    'loss': 0.0,
                    'model': ckpt['state_dict']
                }
            else:
                # Assume it's a state_dict
                paver_ckpt = {
                    'epoch': 0,
                    'loss': 0.0,
                    'model': ckpt if isinstance(ckpt, dict) else ckpt
                }
            
            torch.save(paver_ckpt, output_file)
            print(f"✓ Successfully extracted checkpoint!")
            print(f"  File: {output_file}")
            print(f"  Size: {os.path.getsize(output_file) / (1024*1024):.2f} MB")
        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            sys.exit(1)
    else:
        print(f"Could not find checkpoint file at: {data_file}")
        sys.exit(1)
