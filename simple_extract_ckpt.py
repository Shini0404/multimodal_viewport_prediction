#!/usr/bin/env python3
"""
Simple script to extract checkpoint - tries multiple methods
"""

import torch
import os
import sys

archive_path = '/media/user/HDD3/Shini/STAR_VP/paver_ckpt/archive'
output_path = '/media/user/HDD3/Shini/STAR_VP/PAVER/data/log'
os.makedirs(output_path, exist_ok=True)

# Method 1: Try loading the largest file directly
print("Method 1: Loading largest data file...")
data_file = os.path.join(archive_path, 'data', '3')
if os.path.exists(data_file):
    try:
        # Try with different pickle protocols
        for weights_only in [False, True]:
            try:
                print(f"  Trying weights_only={weights_only}...")
                ckpt = torch.load(data_file, map_location='cpu', weights_only=weights_only)
                print(f"  ✓ Successfully loaded!")
                break
            except Exception as e:
                print(f"  ✗ Failed: {e}")
                continue
        
        # Check what we got
        if isinstance(ckpt, dict):
            print(f"  Keys: {list(ckpt.keys())[:10]}")
            if 'model' in ckpt or 'state_dict' in ckpt:
                model_key = 'model' if 'model' in ckpt else 'state_dict'
                paver_ckpt = {
                    'epoch': ckpt.get('epoch', 0),
                    'loss': ckpt.get('loss', 0.0),
                    'model': ckpt[model_key]
                }
            else:
                # Assume entire dict is state_dict
                paver_ckpt = {
                    'epoch': 0,
                    'loss': 0.0,
                    'model': ckpt
                }
        else:
            # Assume it's a state_dict directly
            paver_ckpt = {
                'epoch': 0,
                'loss': 0.0,
                'model': ckpt
            }
        
        output_file = os.path.join(output_path, 'paver_pretrained.pt')
        torch.save(paver_ckpt, output_file)
        print(f"\n✓ Successfully saved checkpoint to: {output_file}")
        print(f"  Size: {os.path.getsize(output_file) / (1024*1024):.2f} MB")
        sys.exit(0)
        
    except Exception as e:
        print(f"  ✗ Failed: {e}")

# Method 2: Try other large files
print("\nMethod 2: Trying other large files...")
large_files = ['18', '16', '11', '12', '7']
for fname in large_files:
    data_file = os.path.join(archive_path, 'data', fname)
    if os.path.exists(data_file):
        try:
            print(f"  Trying {fname}...")
            ckpt = torch.load(data_file, map_location='cpu', weights_only=False)
            if isinstance(ckpt, dict) and ('model' in ckpt or 'state_dict' in ckpt):
                model_key = 'model' if 'model' in ckpt else 'state_dict'
                paver_ckpt = {
                    'epoch': ckpt.get('epoch', 0),
                    'loss': ckpt.get('loss', 0.0),
                    'model': ckpt[model_key]
                }
                output_file = os.path.join(output_path, 'paver_pretrained.pt')
                torch.save(paver_ckpt, output_file)
                print(f"  ✓ Successfully extracted from {fname}!")
                print(f"  Saved to: {output_file}")
                sys.exit(0)
        except Exception as e:
            print(f"  ✗ Failed: {str(e)[:50]}...")
            continue

print("\n✗ Could not extract checkpoint automatically.")
print("You may need to install sacred library:")
print("  pip install sacred")
print("\nOr manually extract using Sacred's tools.")
