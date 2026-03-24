#!/usr/bin/env python3
"""
Extract checkpoint from Sacred archive using Sacred's API
"""

import sys
import os
import torch
from pathlib import Path

try:
    from sacred.observers import FileStorageObserver
    
    archive_path = Path('/media/user/HDD3/Shini/STAR_VP/paver_ckpt/archive')
    output_path = Path('/media/user/HDD3/Shini/STAR_VP/PAVER/data/log')
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("Loading Sacred observer...")
    observer = FileStorageObserver.create(str(archive_path))
    
    # Get all runs
    print("Finding runs...")
    run_dirs = list(archive_path.glob('*'))
    run_dirs = [d for d in run_dirs if d.is_dir() and d.name.isdigit()]
    
    if not run_dirs:
        # Try reading from the data.pkl
        import pickle
        with open(archive_path / 'data.pkl', 'rb') as f:
            data = pickle.load(f)
            print(f"Loaded data.pkl, type: {type(data)}")
            if isinstance(data, dict):
                print(f"Keys: {list(data.keys())[:10]}")
                # Try to find checkpoint path
                if 'checkpoint' in data:
                    ckpt_path = data['checkpoint']
                    print(f"Found checkpoint path: {ckpt_path}")
                    if os.path.exists(ckpt_path):
                        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
                        if isinstance(ckpt, dict) and 'model' in ckpt:
                            paver_ckpt = ckpt
                        elif isinstance(ckpt, dict) and 'state_dict' in ckpt:
                            paver_ckpt = {'epoch': 0, 'loss': 0.0, 'model': ckpt['state_dict']}
                        else:
                            paver_ckpt = {'epoch': 0, 'loss': 0.0, 'model': ckpt}
                        output_file = output_path / 'paver_pretrained.pt'
                        torch.save(paver_ckpt, output_file)
                        print(f"✓ Saved to: {output_file}")
                        sys.exit(0)
    else:
        # Try loading from run directories
        latest_run = sorted(run_dirs, key=lambda x: int(x.name))[-1]
        print(f"Found latest run: {latest_run.name}")
        
        # Check for checkpoint in run info
        run_info_file = latest_run / 'run.json'
        if run_info_file.exists():
            import json
            with open(run_info_file) as f:
                run_info = json.load(f)
                print(f"Run info keys: {list(run_info.keys())[:10]}")
                if 'checkpoint' in run_info:
                    ckpt_path = run_info['checkpoint']
                    print(f"Found checkpoint path: {ckpt_path}")
                    if os.path.exists(ckpt_path):
                        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
                        if isinstance(ckpt, dict) and 'model' in ckpt:
                            paver_ckpt = ckpt
                        elif isinstance(ckpt, dict) and 'state_dict' in ckpt:
                            paver_ckpt = {'epoch': 0, 'loss': 0.0, 'model': ckpt['state_dict']}
                        else:
                            paver_ckpt = {'epoch': 0, 'loss': 0.0, 'model': ckpt}
                        output_file = output_path / 'paver_pretrained.pt'
                        torch.save(paver_ckpt, output_file)
                        print(f"✓ Saved to: {output_file}")
                        sys.exit(0)
        
        # Try loading checkpoint files directly from run directory
        ckpt_files = list(latest_run.glob('*.pt')) + list(latest_run.glob('*.pth'))
        if ckpt_files:
            print(f"Found checkpoint files: {ckpt_files}")
            ckpt_file = ckpt_files[0]
            ckpt = torch.load(ckpt_file, map_location='cpu', weights_only=False)
            if isinstance(ckpt, dict) and 'model' in ckpt:
                paver_ckpt = ckpt
            elif isinstance(ckpt, dict) and 'state_dict' in ckpt:
                paver_ckpt = {'epoch': 0, 'loss': 0.0, 'model': ckpt['state_dict']}
            else:
                paver_ckpt = {'epoch': 0, 'loss': 0.0, 'model': ckpt}
            output_file = output_path / 'paver_pretrained.pt'
            torch.save(paver_ckpt, output_file)
            print(f"✓ Saved to: {output_file}")
            sys.exit(0)
    
    print("\n✗ Could not find checkpoint in expected locations.")
    print("The Sacred archive format may require manual extraction.")
    print("\nAlternative: You can try training from scratch or contact the PAVER authors")
    print("for a checkpoint in standard PyTorch format.")
    
except Exception as e:
    import traceback
    print(f"Error: {e}")
    traceback.print_exc()
    sys.exit(1)
