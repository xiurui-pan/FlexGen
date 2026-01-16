"""
The Llama-2 model configurations and weight downloading utilities.
"""

import argparse
import dataclasses
import glob
import os
import shutil

import numpy as np
from tqdm import tqdm


@dataclasses.dataclass(frozen=True)
class Llama2Config:
    name: str = "llama2-7b"
    num_hidden_layers: int = 32
    max_seq_len: int = 4096
    hidden_size: int = 4096
    n_head: int = 32
    n_kv_head: int = 32  # For GQA, this is smaller than n_head (e.g., 8 for 70B)
    input_dim: int = 4096
    ffn_embed_dim: int = 11008
    vocab_size: int = 32000
    layer_norm_eps: float = 0.00001
    pad_token_id: int = 0
    dtype: type = np.float16
    rope_theta: float = 10000.0
    rope_scaling: dict = None
    multiple_of: int = 256

    def model_bytes(self):
        h = self.input_dim
        n_head = self.n_head
        n_kv_head = self.n_kv_head
        return 2 * (self.num_hidden_layers * (
        # self-attention: q_proj, k_proj, v_proj, o_proj
        h * (h + 1) + h * ((h // n_head) * n_kv_head + 1) + 
        h * ((h // n_head) * n_kv_head + 1) + h * (h + 1) +
        # mlp: gate_proj, up_proj, down_proj
        h * (self.ffn_embed_dim + 1) + h * (self.ffn_embed_dim + 1) + 
        self.ffn_embed_dim * (h + 1) +
        # layer norm: input_layernorm, post_attention_layernorm
        h * 4) +
        # embedding: tok_embeddings
        self.vocab_size * h +
        # output norm
        h * 2)

    def cache_bytes(self, batch_size, seq_len):
        n_kv_head = self.n_kv_head
        head_dim = self.input_dim // self.n_head
        return 2 * batch_size * seq_len * self.num_hidden_layers * n_kv_head * head_dim * 2

    def hidden_bytes(self, batch_size, seq_len):
        return batch_size * seq_len * self.input_dim * 2


def get_llama2_config(name, **kwargs):
    if "/" in name:
        name = name.split("/")[-1]
    name = name.lower()

    if name == "llama2-7b":
        config = Llama2Config(name=name,
            max_seq_len=4096, num_hidden_layers=32, n_head=32,
            n_kv_head=32,  # MHA for 7B
            hidden_size=4096, input_dim=4096, ffn_embed_dim=11008,
            vocab_size=32000,
        )
    elif name == "llama2-13b":
        config = Llama2Config(name=name,
            max_seq_len=4096, num_hidden_layers=40, n_head=40,
            n_kv_head=40,  # MHA for 13B
            hidden_size=5120, input_dim=5120, ffn_embed_dim=13824,
            vocab_size=32000,
        )
    elif name == "llama2-70b":
        config = Llama2Config(name=name,
            max_seq_len=4096, num_hidden_layers=80, n_head=64,
            n_kv_head=8,  # GQA: 64 query heads, 8 key/value heads
            hidden_size=8192, input_dim=8192, ffn_embed_dim=28672,
            vocab_size=32000,
        )
    elif "chinese-llama-2-7b" in name:
        config = Llama2Config(name=name,
            max_seq_len=4096, num_hidden_layers=32, n_head=32,
            n_kv_head=32,  # MHA for Chinese-Llama-2-7B
            hidden_size=4096, input_dim=4096, ffn_embed_dim=11008,
            vocab_size=32000,  # Chinese-Llama-2 uses the same vocab size
        )
    else:
        raise ValueError(f"Invalid model name: {name}")

    return dataclasses.replace(config, **kwargs)


def download_llama2_weights(model_name, path):
    """Download weights from huggingface."""
    from huggingface_hub import snapshot_download
    import torch

    print(f"Load the pre-trained pytorch weights of {model_name} from huggingface. "
          f"The downloading and cpu loading can take dozens of minutes. "
          f"If it seems to get stuck, you can monitor the progress by "
          f"checking the memory usage of this process.")

    # Construct HuggingFace model name
    if "chinese-llama-2" in model_name.lower():
        # Use the open-source Chinese-Llama-2 model from LinkSoul
        hf_model_name = "LinkSoul/Chinese-Llama-2-7b"
    elif "llama2" in model_name.lower():
        if "70b" in model_name.lower():
            hf_model_name = "meta-llama/Llama-2-70b-hf"
        elif "13b" in model_name.lower():
            hf_model_name = "meta-llama/Llama-2-13b-hf"
        elif "7b" in model_name.lower():
            hf_model_name = "meta-llama/Llama-2-7b-hf"
        else:
            raise ValueError(f"Unsupported Llama-2 model: {model_name}")
    else:
        raise ValueError("Invalid model name. Only Llama-2 models are supported.")

    folder = snapshot_download(hf_model_name, allow_patterns="*.bin")
    bin_files = glob.glob(os.path.join(folder, "*.bin"))

    if "/" in model_name:
        model_name = model_name.split("/")[-1].lower()
    path = os.path.join(path, f"{model_name}-np")
    path = os.path.abspath(os.path.expanduser(path))
    os.makedirs(path, exist_ok=True)

    for bin_file in tqdm(bin_files, desc="Convert format"):
        state = torch.load(bin_file, map_location="cpu")
        for name, param in tqdm(state.items(), leave=False):
            name = name.replace("model.", "")
            # Convert Llama-2 weight names to match our expected format
            name = name.replace("tok_embeddings", "embed_tokens")
            name = name.replace("attention.wq", "self_attn.q_proj")
            name = name.replace("attention.wk", "self_attn.k_proj")
            name = name.replace("attention.wv", "self_attn.v_proj")
            name = name.replace("attention.wo", "self_attn.o_proj")
            name = name.replace("feed_forward.w1", "mlp.gate_proj")
            name = name.replace("feed_forward.w2", "mlp.down_proj")
            name = name.replace("feed_forward.w3", "mlp.up_proj")
            name = name.replace("attention_norm", "input_layernorm")
            name = name.replace("ffn_norm", "post_attention_layernorm")
            name = name.replace("norm", "norm")
            name = name.replace("output", "lm_head")
            
            param_path = os.path.join(path, name)
            with open(param_path, "wb") as f:
                np.save(f, param.cpu().detach().numpy())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, 
                        help="Llama-2 model name (e.g., llama2-7b, llama2-13b, llama2-70b)")
    parser.add_argument("--path", type=str, default="~/llama2_weights")
    args = parser.parse_args()

    download_llama2_weights(args.model, args.path)
