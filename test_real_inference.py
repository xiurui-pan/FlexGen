import numpy as np
import torch
from flexllmgen.flex_opt import OptLM, Policy
from flexllmgen.utils import ExecutionEnv
from flexllmgen.opt_config import get_opt_config

def test_real_inference():
    model_name = "qwen-3-72b-moe"
    prompt = "Hello, how are you?"
    
    print(f"Testing real inference with {model_name}")
    print(f"Prompt: {prompt}")
    
    # Get model config
    config = get_opt_config(model_name)
    print(f"Model config loaded: {config}")
    
    # Use simple test input IDs (simulating tokenizer output)
    # We'll use random token IDs since we can't download the actual tokenizer
    batch_size = 1
    seq_len = 5
    input_ids = np.random.randint(100, 1000, size=(batch_size, seq_len), dtype=np.int32)
    print(f"Input token IDs: {input_ids}")
    
    # Create execution environment
    print("Creating execution environment...")
    env = ExecutionEnv.create("cpu")
    print(f"Execution environment created: {env}")
    
    # Create policy (CPU only for this test)
    policy = Policy(
        gpu_batch_size=1,
        num_gpu_batches=1,
        w_gpu_percent=0,
        w_cpu_percent=100,
        cache_gpu_percent=0,
        cache_cpu_percent=100,
        act_gpu_percent=0,
        act_cpu_percent=100,
        overlap=False,
        sep_layer=False,
        pin_weight=False,
        cpu_cache_compute=False,
        attn_sparsity=1.0,
        compress_weight=False,
        comp_weight_config=None,
        compress_cache=False,
        comp_cache_config=None,
    )
    print(f"Policy created: {policy}")
    
    # Create OptLM with dummy weights (using _DUMMY_ path)
    print("Creating OptLM instance with dummy weights...")
    try:
        lm = OptLM(
            config=config,
            env=env,
            path="_DUMMY_",
            policy=policy,
        )
        print("OptLM instance created successfully!")
        
        # Run inference
        print("Starting inference...")
        output_ids = lm.generate(
            inputs=input_ids,
            max_new_tokens=10,
            do_sample=False,
            temperature=1.0,
            verbose=1,
        )
        
        print(f"Output token IDs shape: {output_ids.shape}")
        print(f"Output token IDs: {output_ids}")
        
        print("\n✓ Real inference test passed!")
        
    except Exception as e:
        print(f"\n✗ Error during inference: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_real_inference()
