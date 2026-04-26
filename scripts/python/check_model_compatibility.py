"""
PyTorch Model Compatibility Checker
====================================

Verify if a .pt checkpoint saved from Google Colab is compatible with your local setup.

This script:
1. Loads checkpoint with device mapping (CPU/CUDA)
2. Creates fresh model architecture
3. Compares architecture keys vs checkpoint keys
4. Identifies missing/unexpected keys
5. Handles loading with strict=False for flexibility
6. Reports detailed compatibility status

Usage:
    python check_model_compatibility.py \
        --checkpoint models/solidity_model_colab/best_model.pt \
        --device cpu \
        --verbose
"""

import torch
import torch.nn as nn
import argparse
import json
from pathlib import Path
from typing import Dict, Set, Tuple
import sys

# Add project root
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from backend.model.assbert_model import ASSBertClassifier, create_assbert_model_and_tokenizer
from backend.model.infer import VulnerabilityInference


def load_checkpoint_info(checkpoint_path: str) -> Dict:
    """Load checkpoint and extract metadata."""
    print(f"\n{'='*80}")
    print(f"STEP 1: Loading Checkpoint Metadata")
    print(f"{'='*80}")
    
    checkpoint_path = Path(checkpoint_path)
    
    if not checkpoint_path.exists():
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return None
    
    print(f"✓ Checkpoint file found: {checkpoint_path}")
    print(f"  File size: {checkpoint_path.stat().st_size / (1024**2):.2f} MB")
    
    # Load checkpoint
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        print(f"✓ Checkpoint loaded successfully (device: cpu)")
    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")
        return None
    
    # Analyze checkpoint structure
    if isinstance(checkpoint, dict):
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
            print(f"✓ Checkpoint contains 'state_dict' key")
        elif 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            print(f"✓ Checkpoint contains 'model_state_dict' key")
        else:
            # Assume entire dict is state_dict
            state_dict = checkpoint
            print(f"✓ Checkpoint is raw state_dict")
    else:
        state_dict = checkpoint
    
    # Get state dict keys
    checkpoint_keys = set(state_dict.keys())
    print(f"✓ Checkpoint has {len(checkpoint_keys)} keys")
    
    return {
        'checkpoint': checkpoint,
        'state_dict': state_dict,
        'keys': checkpoint_keys,
        'path': checkpoint_path
    }


def get_model_architecture_keys(device: str = 'cpu', num_classes: int = 5) -> Dict:
    """Create fresh model and extract expected architecture keys."""
    print(f"\n{'='*80}")
    print(f"STEP 2: Creating Fresh Model Architecture")
    print(f"{'='*80}")
    
    try:
        # Create model
        model, tokenizer = create_assbert_model_and_tokenizer(
            model_name="microsoft/codebert-base",
            num_classes=num_classes,
            device=device
        )
        model = model.to(device)
        print(f"✓ Model created successfully on {device}")
        print(f"  Architecture: ASSBertClassifier")
        print(f"  Num classes: {num_classes}")
        print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # Get state dict keys
        model_keys = set(model.state_dict().keys())
        print(f"✓ Model architecture has {len(model_keys)} keys")
        
        return {
            'model': model,
            'state_dict': model.state_dict(),
            'keys': model_keys
        }
    except Exception as e:
        print(f"❌ Error creating model: {e}")
        return None


def compare_keys(model_info: Dict, checkpoint_info: Dict) -> Dict:
    """Compare model architecture keys with checkpoint keys."""
    print(f"\n{'='*80}")
    print(f"STEP 3: Comparing Architecture Keys vs Checkpoint Keys")
    print(f"{'='*80}")
    
    model_keys = model_info['keys']
    checkpoint_keys = checkpoint_info['keys']
    
    # Find differences
    missing_keys = model_keys - checkpoint_keys  # In model, not in checkpoint
    unexpected_keys = checkpoint_keys - model_keys  # In checkpoint, not in model
    matching_keys = model_keys & checkpoint_keys  # In both
    
    print(f"\n📊 Key Statistics:")
    print(f"  Model keys:       {len(model_keys)}")
    print(f"  Checkpoint keys:  {len(checkpoint_keys)}")
    print(f"  Matching keys:    {len(matching_keys)} ({100*len(matching_keys)/len(model_keys):.1f}%)")
    print(f"  Missing keys:     {len(missing_keys)}")
    print(f"  Unexpected keys:  {len(unexpected_keys)}")
    
    if missing_keys:
        print(f"\n⚠️  MISSING KEYS (in model, not in checkpoint):")
        for key in sorted(missing_keys)[:10]:
            print(f"    - {key}")
        if len(missing_keys) > 10:
            print(f"    ... and {len(missing_keys) - 10} more")
    
    if unexpected_keys:
        print(f"\n⚠️  UNEXPECTED KEYS (in checkpoint, not in model):")
        for key in sorted(unexpected_keys)[:10]:
            print(f"    - {key}")
        if len(unexpected_keys) > 10:
            print(f"    ... and {len(unexpected_keys) - 10} more")
    
    return {
        'missing_keys': missing_keys,
        'unexpected_keys': unexpected_keys,
        'matching_keys': matching_keys,
        'match_ratio': len(matching_keys) / len(model_keys) if model_keys else 0
    }


def detect_checkpoint_format(checkpoint_info: Dict) -> Dict:
    """Detect checkpoint format and origins."""
    print(f"\n{'='*80}")
    print(f"STEP 4: Detecting Checkpoint Format")
    print(f"{'='*80}")
    
    state_dict = checkpoint_info['state_dict']
    keys = checkpoint_info['keys']
    
    # Check for Colab classifier-head pattern
    if any('net.' in k for k in keys):
        print(f"✓ Colab classifier-head format detected")
        print(f"  Keys use 'net.' prefix (original Colab training)")
        return {'format': 'colab_head', 'detected': True}
    
    # Check for standard ASSBert format
    if any('encoder' in k for k in keys) and any('classifier' in k for k in keys):
        print(f"✓ Standard ASSBert format detected")
        print(f"  Keys: encoder.*, attention_pooling.*, classifier.*")
        return {'format': 'assbert_standard', 'detected': True}
    
    # Check for encoder-only (frozen encoder)
    if any('encoder' in k for k in keys) and not any('classifier' in k for k in keys):
        print(f"⚠️  Encoder-only checkpoint detected")
        print(f"  May be a pre-trained encoder without classifier head")
        return {'format': 'encoder_only', 'detected': True}
    
    # Unknown format
    print(f"⚠️  Unknown checkpoint format")
    print(f"  Sample keys: {list(keys)[:5]}")
    return {'format': 'unknown', 'detected': False}


def attempt_load(model: nn.Module, state_dict: Dict, strict: bool = True, device: str = 'cpu') -> Tuple[bool, Dict]:
    """Attempt to load state dict into model."""
    print(f"\n{'='*80}")
    print(f"STEP 5: Attempting State Dict Load")
    print(f"{'='*80}")
    
    print(f"Loading with strict={strict}")
    
    try:
        # Try loading
        incompatible_keys = model.load_state_dict(state_dict, strict=strict)
        
        if strict:
            print(f"✓ State dict loaded successfully (strict mode)")
        else:
            print(f"✓ State dict loaded with warnings")
            if incompatible_keys.missing_keys:
                print(f"  Missing keys ({len(incompatible_keys.missing_keys)}):")
                for key in incompatible_keys.missing_keys[:5]:
                    print(f"    - {key}")
                if len(incompatible_keys.missing_keys) > 5:
                    print(f"    ... and {len(incompatible_keys.missing_keys) - 5} more")
            
            if incompatible_keys.unexpected_keys:
                print(f"  Unexpected keys ({len(incompatible_keys.unexpected_keys)}):")
                for key in incompatible_keys.unexpected_keys[:5]:
                    print(f"    - {key}")
                if len(incompatible_keys.unexpected_keys) > 5:
                    print(f"    ... and {len(incompatible_keys.unexpected_keys) - 5} more")
        
        return True, {
            'missing_keys': list(incompatible_keys.missing_keys) if hasattr(incompatible_keys, 'missing_keys') else [],
            'unexpected_keys': list(incompatible_keys.unexpected_keys) if hasattr(incompatible_keys, 'unexpected_keys') else []
        }
    
    except RuntimeError as e:
        print(f"❌ Error loading state dict (strict={strict}): {e}")
        
        # Try again with strict=False if strict=True failed
        if strict:
            print(f"\n  Retrying with strict=False...")
            try:
                incompatible_keys = model.load_state_dict(state_dict, strict=False)
                print(f"  ✓ Loaded with strict=False")
                return True, {
                    'missing_keys': list(incompatible_keys.missing_keys) if hasattr(incompatible_keys, 'missing_keys') else [],
                    'unexpected_keys': list(incompatible_keys.unexpected_keys) if hasattr(incompatible_keys, 'unexpected_keys') else []
                }
            except Exception as e2:
                print(f"  ❌ Still failed: {e2}")
                return False, {'error': str(e2)}
        
        return False, {'error': str(e)}


def test_inference(model: nn.Module, device: str = 'cpu') -> bool:
    """Test if model can do forward pass."""
    print(f"\n{'='*80}")
    print(f"STEP 6: Testing Inference Capability")
    print(f"{'='*80}")
    
    try:
        model.eval()
        
        # Create dummy input
        batch_size = 2
        seq_length = 512
        dummy_input_ids = torch.randint(0, 1000, (batch_size, seq_length))
        dummy_attention_mask = torch.ones((batch_size, seq_length))
        
        dummy_input_ids = dummy_input_ids.to(device)
        dummy_attention_mask = dummy_attention_mask.to(device)
        
        print(f"Testing forward pass with batch_size={batch_size}, seq_length={seq_length}")
        
        with torch.no_grad():
            output = model(input_ids=dummy_input_ids, attention_mask=dummy_attention_mask)
        
        # Check output
        if isinstance(output, dict):
            print(f"✓ Forward pass successful (dict output)")
            print(f"  Output keys: {list(output.keys())}")
            if 'logits' in output:
                logits = output['logits']
                print(f"  Logits shape: {logits.shape}")
                print(f"  Logits dtype: {logits.dtype}")
        else:
            print(f"✓ Forward pass successful (tensor output)")
            print(f"  Output shape: {output.shape}")
        
        return True
    
    except Exception as e:
        print(f"❌ Forward pass failed: {e}")
        return False


def generate_compatibility_report(checkpoint_path: str, device: str = 'cpu', verbose: bool = False):
    """Generate full compatibility report."""
    print(f"\n{'='*80}")
    print(f"PYTORCH MODEL COMPATIBILITY CHECK")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Device: {device}")
    print(f"{'='*80}")
    
    # Step 1: Load checkpoint
    checkpoint_info = load_checkpoint_info(checkpoint_path)
    if not checkpoint_info:
        print("\n❌ COMPATIBILITY CHECK FAILED: Could not load checkpoint")
        return False
    
    # Step 2: Create model
    model_info = get_model_architecture_keys(device=device, num_classes=5)
    if not model_info:
        print("\n❌ COMPATIBILITY CHECK FAILED: Could not create model")
        return False
    
    # Step 3: Compare keys
    key_comparison = compare_keys(model_info, checkpoint_info)
    
    # Step 4: Detect format
    format_info = detect_checkpoint_format(checkpoint_info)
    
    # Step 5: Attempt load
    load_success, load_info = attempt_load(
        model_info['model'],
        checkpoint_info['state_dict'],
        strict=False,
        device=device
    )
    
    # Step 6: Test inference
    if load_success:
        inference_success = test_inference(model_info['model'], device=device)
    else:
        inference_success = False
    
    # Generate final report
    print(f"\n{'='*80}")
    print(f"COMPATIBILITY SUMMARY")
    print(f"{'='*80}")
    
    print(f"\n📋 Checkpoint Status:")
    print(f"  Format: {format_info['format']}")
    print(f"  Key match ratio: {key_comparison['match_ratio']*100:.1f}%")
    print(f"  Missing keys: {len(key_comparison['missing_keys'])}")
    print(f"  Unexpected keys: {len(key_comparison['unexpected_keys'])}")
    
    print(f"\n✅ Loading Status:")
    print(f"  Loads with strict=False: {'✓ Yes' if load_success else '❌ No'}")
    print(f"  Inference works: {'✓ Yes' if inference_success else '❌ No'}")
    
    # Overall compatibility
    is_compatible = load_success and inference_success and key_comparison['match_ratio'] > 0.9
    
    print(f"\n{'='*80}")
    if is_compatible:
        print(f"✅ COMPATIBLE: Model checkpoint is ready to use!")
    elif load_success and inference_success:
        print(f"⚠️  PARTIALLY COMPATIBLE: Works but with key mismatches")
    else:
        print(f"❌ NOT COMPATIBLE: Checkpoint cannot be loaded")
    print(f"{'='*80}\n")
    
    return is_compatible


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Check PyTorch model checkpoint compatibility"
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        default='models/solidity_model_colab/best_model.pt',
        help='Path to .pt checkpoint'
    )
    parser.add_argument(
        '--device',
        type=str,
        choices=['cpu', 'cuda'],
        default='cpu',
        help='Device for loading (cpu or cuda)'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Verbose output'
    )
    
    args = parser.parse_args()
    
    is_compatible = generate_compatibility_report(
        checkpoint_path=args.checkpoint,
        device=args.device,
        verbose=args.verbose
    )
    
    sys.exit(0 if is_compatible else 1)
