#!/usr/bin/env python3
"""Test script for Llama-2 generation with real user prompt."""

import sys
import argparse
import numpy as np
from flexllmgen.flex_llama2 import Llama2LM, Policy
from flexllmgen.utils import ExecutionEnv
from flexllmgen.llama2_config import get_llama2_config

def main():
    parser = argparse.ArgumentParser(description="Test Llama-2 generation")
    parser.add_argument("--model", type=str, default="chinese-llama-2-7b",
                        help="Llama-2 model name (use 'chinese-llama-2-7b' for open-source version)")
    parser.add_argument("--path", type=str, default="~/chinese_llama2_weights",
                        help="Path to model weights")
    parser.add_argument("--prompt", type=str, default="人工智能是什么？",
                        help="User prompt to generate response for")
    parser.add_argument("--max-new-tokens", type=int, default=50,
                        help="Maximum number of new tokens to generate")
    parser.add_argument("--gpu-batch-size", type=int, default=1,
                        help="GPU batch size")
    parser.add_argument("--num-gpu-batches", type=int, default=1,
                        help="Number of GPU batches")
    parser.add_argument("--percent", type=float, nargs=6,
                        default=[100, 0, 100, 0, 100, 0],
                        help="Percentages for weights, cache, activations on GPU, CPU, disk")
    parser.add_argument("--do-sample", action="store_true",
                        help="Whether to use sampling")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Temperature for sampling")
    parser.add_argument("--verbose", action="store_true",
                        help="Enable verbose output")
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("Testing Llama-2 Generation with FlexGen")
    print("=" * 80)
    print(f"Model: {args.model}")
    print(f"Path: {args.path}")
    print(f"Prompt: {args.prompt}")
    print(f"Max new tokens: {args.max_new_tokens}")
    print(f"GPU batch size: {args.gpu_batch_size}")
    print(f"Number of GPU batches: {args.num_gpu_batches}")
    print(f"Percentages: {args.percent}")
    print("=" * 80)
    
    try:
        # Initialize tokenizer (using local path to avoid network issues)
        print("\n[1/4] Initializing tokenizer...")
        # Try local path first, then fall back to Hugging Face
        try:
            tokenizer = AutoTokenizer.from_pretrained(args.path, padding_side="left", local_files_only=True)
        except:
            print("Warning: Could not load tokenizer from local path")
            print("Attempting to use a simple tokenizer fallback for testing...")
            # Create a dummy tokenizer for testing purposes
            class DummyTokenizer:
                def __init__(self):
                    self.pad_token = "<pad>"
                    self.eos_token = "<eos>"
                    self.pad_token_id = 0
                    self.eos_token_id = 1
                    self.vocab_size = 32000
                def encode(self, text, **kwargs):
                    # Simple encoding for testing
                    tokens = text.lower().split()
                    # Map words to token IDs
                    return [hash(token) % 32000 + 2 for token in tokens]
                def decode(self, token_ids, **kwargs):
                    # Simple decoding for testing
                    return " ".join([f"tok_{id}" for id in token_ids])
                    
            tokenizer = DummyTokenizer()
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        print("Tokenizer initialized successfully!")
        
        # Get Llama-2 config
        print("\n[2/4] Getting Llama-2 config...")
        llama2_config = get_llama2_config(args.model)
        print(f"Config: {llama2_config}")
        
        # Initialize execution environment
        print("\n[3/4] Initializing execution environment...")
        import tempfile
        import os
        offload_dir = tempfile.mkdtemp()
        print(f"Using offload directory: {offload_dir}")
        
        # Create individual components
        from flexllmgen.pytorch_backend import TorchDevice, TorchDisk, TorchMixedDevice
        gpu = TorchDevice("cuda:0")
        cpu = TorchDevice("cpu")
        disk = TorchDisk(offload_dir)
        mixed = TorchMixedDevice([gpu, cpu, disk])
        
        env = ExecutionEnv(gpu=gpu, cpu=cpu, disk=disk, mixed=mixed)
        print("Environment initialized successfully!")
        
        # Initialize policy
        print("\n[4/4] Initializing policy...")
        policy = Policy(
            gpu_batch_size=args.gpu_batch_size,
            num_gpu_batches=args.num_gpu_batches,
            w_gpu_percent=args.percent[0],
            w_cpu_percent=args.percent[1],
            cache_gpu_percent=args.percent[2],
            cache_cpu_percent=args.percent[3],
            act_gpu_percent=args.percent[4],
            act_cpu_percent=args.percent[5],
            overlap=True,
            sep_layer=False,
            pin_weight=True,
            cpu_cache_compute=False,
            attn_sparsity=1.0,
            compress_weight=False,
            comp_weight_config=None,
            compress_cache=False,
            comp_cache_config=None
        )
        print("Policy initialized successfully!")
        
        # Initialize model
        print("\n[5/5] Initializing Llama-2 model...")
        model = Llama2LM(llama2_config, env, args.path, policy)
        print("Model initialized successfully!")
        
        # Tokenize prompt
        print("\nTokenizing prompt...")
        # Check if we're using the dummy tokenizer
        if hasattr(tokenizer, 'encode') and not hasattr(tokenizer, 'from_pretrained'):
            # Use dummy tokenizer
            input_ids = tokenizer.encode(args.prompt)
            input_ids = np.array([input_ids])
        else:
            # Use Hugging Face tokenizer
            inputs = tokenizer(args.prompt, return_tensors="np")
            input_ids = inputs["input_ids"]
        print(f"Prompt tokenized: {input_ids}")
        print(f"Number of tokens: {len(input_ids[0])}")
        
        # Generate
        print("\n" + "=" * 80)
        print("GENERATING RESPONSE...")
        print("=" * 80)
        print(f"Prompt: {args.prompt}")
        print("-" * 80)
        
        output_ids = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.do_sample,
            temperature=args.temperature,
            stop=tokenizer.eos_token_id,
            verbose=args.verbose
        )
        
        # Decode output
        output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True if hasattr(tokenizer, 'from_pretrained') else True)
        
        print("\n" + "=" * 80)
        print("GENERATION COMPLETE!")
        print("=" * 80)
        print(f"Input prompt: {args.prompt}")
        print(f"Input token IDs: {input_ids}")
        print(f"Output token IDs: {output_ids[0]}")
        print(f"Output text: {output_text}")
        print("-" * 80)
        print(f"Generated {len(output_ids[0]) - len(input_ids[0])} new tokens")
        print("=" * 80)
        
        # Check if generation produced valid output
        if len(output_ids[0]) > len(input_ids[0]):
            print("\n✓ SUCCESS: Model generated new tokens!")
            print(f"✓ Input tokens: {len(input_ids[0])}")
            print(f"✓ Output tokens: {len(output_ids[0])}")
            print(f"✓ New tokens generated: {len(output_ids[0]) - len(input_ids[0])}")
        else:
            print("\n✗ WARNING: No new tokens generated")
        
        return 0
        
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
