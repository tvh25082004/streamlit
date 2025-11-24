import os
import torch

checkpoint_path = 'models/last_checkpoint.pth'
def check_model_checkpoint(checkpoint_path):
    print("="*60)
    print(f"Checking model checkpoint at: {checkpoint_path}")
    print("="*60)
    # Check if file exists
    if not os.path.exists(checkpoint_path):
        print(f"❌ File not found: {checkpoint_path}")
    else:
        file_size = os.path.getsize(checkpoint_path)
        print(f"✓ File exists")
        print(f"  Path: {checkpoint_path}")
        print(f"  Size: {file_size / 1024:.2f} KB ({file_size / (1024**2):.2f} MB)")
        
        # Try to read file header
        with open(checkpoint_path, 'rb') as f:
            header = f.read(8)
            print(f"  Header (first 8 bytes): {header}")
            
            # Check if it's a valid pickle/torch file
            f.seek(0)
            magic = f.read(4)
            if magic == b'PK\x03\x04':
                print("  ✓ File appears to be a valid ZIP/PyTorch file")
            else:
                print(f"  ⚠ Unexpected magic bytes: {magic}")
        
        # Try loading with different methods
        print("\n" + "="*60)
        print("Attempting to load checkpoint...")
        print("="*60)
        
        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            print("✓ Successfully loaded checkpoint")
            print(f"  Type: {type(checkpoint)}")
            
            if isinstance(checkpoint, dict):
                print(f"  Keys: {list(checkpoint.keys())}")
                for key in checkpoint.keys():
                    print(f"    - {key}: {type(checkpoint[key])}")
            
        except Exception as e:
            print(f"❌ Failed to load: {e}")
            print(f"   Error type: {type(e).__name__}")

def read_model_checkpoint(checkpoint_path):
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        return checkpoint
    except Exception as e:
        print(f"❌ Failed to read checkpoint: {e}")
        return None
if __name__ == "__main__":
    check_model_checkpoint(checkpoint_path)
    checkpoint = read_model_checkpoint(checkpoint_path)
    if checkpoint is not None:
        print("\n" + "="*60)
        print("Checkpoint content preview:")
        print("="*60)
        if isinstance(checkpoint, dict):
            for key in checkpoint.keys():
                print(f"- {key}: {type(checkpoint[key])}")
        else:
            print(f"Checkpoint is of type: {type(checkpoint)}")