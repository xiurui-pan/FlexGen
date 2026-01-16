import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
from flexllmgen.opt_config import get_opt_config
from flexllmgen.pytorch_backend import TorchDevice, TorchTensor

def test_gqa_config():
    """测试qwen-3-8b模型的GQA配置是否正确加载"""
    print("=" * 60)
    print("测试1: GQA配置验证")
    print("=" * 60)
    
    try:
        config = get_opt_config("qwen-3-8b")
        print(f"模型名称: {config.name}")
        print(f"是否启用GQA: {config.gqa}")
        print(f"查询头数量 (n_head): {config.n_head}")
        print(f"KV头数量 (n_kv_head): {config.n_kv_head}")
        print(f"激活函数: {config.activation_fn}")
        print(f"隐藏层大小: {config.hidden_size}")
        print(f"FFN嵌入维度: {config.ffn_embed_dim}")
        print(f"词表大小: {config.vocab_size}")
        
        # 验证GQA配置
        assert config.gqa == True, "GQA应该启用"
        assert config.n_head == 16, "查询头数量应该为16"
        assert config.n_kv_head == 8, "KV头数量应该为8"
        assert config.n_head % config.n_kv_head == 0, "查询头数量应该是KV头数量的整数倍"
        print("\n✓ GQA配置验证通过!")
        print(f"  每个KV头对应 {config.n_head // config.n_kv_head} 个查询头")
        
    except Exception as e:
        print(f"\n✗ GQA配置验证失败: {e}")
        return False
    
    return True

def test_moe_config():
    """测试qwen-3-72b-moe模型的MoE配置是否正确加载"""
    print("\n" + "=" * 60)
    print("测试2: MoE配置验证")
    print("=" * 60)
    
    try:
        config = get_opt_config("qwen-3-72b-moe")
        print(f"模型名称: {config.name}")
        print(f"是否启用MoE: {config.moe}")
        print(f"专家数量: {config.num_experts}")
        print(f"Top-K路由: {config.top_k}")
        print(f"专家容量: {config.expert_capacity}")
        print(f"隐藏层大小: {config.hidden_size}")
        print(f"激活函数: {config.activation_fn}")
        
        # 验证MoE配置
        assert config.moe == True, "MoE应该启用"
        assert config.num_experts == 128, "专家数量应该为128"
        assert config.top_k == 2, "Top-K应该为2"
        print("\n✓ MoE配置验证通过!")
        
    except Exception as e:
        print(f"\n✗ MoE配置验证失败: {e}")
        return False
    
    return True

def test_gqa_mha_forward():
    """测试GQA模式下的多头注意力前向传播"""
    print("\n" + "=" * 60)
    print("测试3: GQA多头注意力前向传播")
    print("=" * 60)
    
    try:
        # 创建模拟配置
        from dataclasses import dataclass
        @dataclass
        class MockConfig:
            gqa = True
            n_head = 16
            n_kv_head = 8
            hidden_size = 4096
            vocab_size = 151936
            pad_token_id = 151935
            activation_fn = "silu"
        
        config = MockConfig()
        
        # 创建PyTorch后端
        compute = TorchDevice("cpu")
        
        # 创建模拟输入
        batch_size = 2
        seq_len = 128
        head_dim = config.hidden_size // config.n_head
        
        # 随机输入（包装为TorchTensor）
        inputs = TorchTensor.create_from_torch(
            torch.randn(batch_size, seq_len, config.hidden_size),
            compute
        )
        
        # 在GQA模式下，K和V的投影维度应该是 n_kv_head * head_dim
        kv_dim = config.n_kv_head * head_dim
        
        # 模拟权重（包装为TorchTensor）
        w_q = TorchTensor.create_from_torch(
            torch.randn(config.hidden_size, config.hidden_size),
            compute
        )
        b_q = TorchTensor.create_from_torch(
            torch.randn(config.hidden_size),
            compute
        )
        w_k = TorchTensor.create_from_torch(
            torch.randn(kv_dim, config.hidden_size),
            compute
        )
        b_k = TorchTensor.create_from_torch(
            torch.randn(kv_dim),
            compute
        )
        w_v = TorchTensor.create_from_torch(
            torch.randn(kv_dim, config.hidden_size),
            compute
        )
        b_v = TorchTensor.create_from_torch(
            torch.randn(kv_dim),
            compute
        )
        w_out = TorchTensor.create_from_torch(
            torch.randn(config.hidden_size, config.hidden_size),
            compute
        )
        b_out = TorchTensor.create_from_torch(
            torch.randn(config.hidden_size),
            compute
        )
        w_ln = TorchTensor.create_from_torch(
            torch.randn(config.hidden_size),
            compute
        )
        b_ln = TorchTensor.create_from_torch(
            torch.randn(config.hidden_size),
            compute
        )
        
        # 注意力掩码 (b, s) - 允许所有位置被关注（布尔类型）
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
        
        # 测试MHA前向传播
        print(f"输入形状: {inputs.shape}")
        print(f"配置: GQA={config.gqa}, n_head={config.n_head}, n_kv_head={config.n_kv_head}")
        print(f"头维度: {head_dim}")
        print(f"计算设备: {compute.dev}")
        
        output, k_cache, v_cache = compute.mha(
            inputs=inputs,
            attention_mask=attention_mask,
            w_q=w_q,
            b_q=b_q,
            w_k=w_k,
            b_k=b_k,
            w_v=w_v,
            b_v=b_v,
            w_out=w_out,
            b_out=b_out,
            w_ln=w_ln,
            b_ln=b_ln,
            n_head=config.n_head,
            n_kv_head=config.n_kv_head,
            gqa=config.gqa,
            donate=[False] * 9,
            compress_cache=False,
            comp_config=None
        )
        
        print(f"\n输出形状: {output.shape}")
        print(f"K缓存形状: {k_cache.shape}")
        print(f"V缓存形状: {v_cache.shape}")
        
        # 验证输出形状
        assert output.shape == (batch_size, seq_len, config.hidden_size), "输出形状不正确"
        assert k_cache.shape[1] == batch_size * config.n_kv_head, f"K缓存头数量应该为{batch_size * config.n_kv_head}，实际为{k_cache.shape[1]}"
        assert v_cache.shape[1] == batch_size * config.n_kv_head, f"V缓存头数量应该为{batch_size * config.n_kv_head}，实际为{v_cache.shape[1]}"
        
        print("\n✓ MHA前向传播测试通过!")
        print(f"  输出形状验证正确")
        print(f"  KV缓存头数量正确 ({config.n_kv_head} 个头)")
        
    except Exception as e:
        print(f"\n✗ MHA前向传播测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

def test_moe_forward():
    """测试MoE前向传播"""
    print("\n" + "=" * 60)
    print("测试4: MoE前向传播")
    print("=" * 60)
    
    try:
        # 创建模拟配置
        from dataclasses import dataclass
        @dataclass
        class MockConfig:
            moe = True
            num_experts = 8
            top_k = 2
            expert_capacity = 64
            hidden_size = 4096
            ffn_embed_dim = 4096 * 4
            activation_fn = "silu"
        
        config = MockConfig()
        
        # 创建PyTorch后端
        compute = TorchDevice("cpu")
        
        # 创建模拟输入
        batch_size = 2
        seq_len = 128
        
        # 随机输入（包装为TorchTensor）
        inputs = TorchTensor.create_from_torch(
            torch.randn(batch_size, seq_len, config.hidden_size),
            compute
        )
        
        # 模拟权重: 每个专家有wi和wo（包装为TorchTensor）
        # FFN结构: hidden_size -> ffn_embed_dim -> hidden_size
        expert_weights = []
        for i in range(config.num_experts):
            wi = TorchTensor.create_from_torch(
                torch.randn(config.ffn_embed_dim, config.hidden_size),
                compute
            )
            bi = TorchTensor.create_from_torch(
                torch.randn(config.ffn_embed_dim),
                compute
            )
            wo = TorchTensor.create_from_torch(
                torch.randn(config.hidden_size, config.ffn_embed_dim),
                compute
            )
            bo = TorchTensor.create_from_torch(
                torch.randn(config.hidden_size),
                compute
            )
            expert_weights.extend([wi, bi, wo, bo])
        
        # 门控网络权重（包装为TorchTensor）: hidden_size -> num_experts
        gate_w = TorchTensor.create_from_torch(
            torch.randn(config.num_experts, config.hidden_size),
            compute
        )
        gate_b = TorchTensor.create_from_torch(
            torch.randn(config.num_experts),
            compute
        )
        
        # LayerNorm权重（包装为TorchTensor）
        w_ln = TorchTensor.create_from_torch(
            torch.randn(config.hidden_size),
            compute
        )
        b_ln = TorchTensor.create_from_torch(
            torch.randn(config.hidden_size),
            compute
        )
        
        print(f"输入形状: {inputs.shape}")
        print(f"配置: num_experts={config.num_experts}, top_k={config.top_k}, expert_capacity={batch_size * seq_len}")
        print(f"FFN维度: {config.ffn_embed_dim}")
        print(f"激活函数: {config.activation_fn}")
        print(f"计算设备: {compute.dev}")
        
        # 测试MoE前向传播
        output = compute.moe(
            inputs=inputs,
            expert_weights=expert_weights,
            gate_w=gate_w,
            gate_b=gate_b,
            w_ln=w_ln,
            b_ln=b_ln,
            num_experts=config.num_experts,
            top_k=config.top_k,
            expert_capacity=batch_size * seq_len,
            donate=[False] * 6,
            activation_fn=config.activation_fn
        )
        
        print(f"\n输出形状: {output.shape}")
        
        # 验证输出形状
        assert output.shape == (batch_size, seq_len, config.hidden_size), "输出形状不正确"
        
        print("\n✓ MoE前向传播测试通过!")
        print(f"  输出形状验证正确")
        
    except Exception as e:
        print(f"\n✗ MoE前向传播测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

def test_mlp_activation_functions():
    """测试不同激活函数的MLP前向传播"""
    print("\n" + "=" * 60)
    print("测试5: MLP激活函数测试")
    print("=" * 60)
    
    try:
        hidden_size = 4096
        ffn_dim = hidden_size * 4
        
        # 创建PyTorch后端
        compute = TorchDevice("cpu")
        
        # 创建模拟输入
        batch_size = 1
        seq_len = 32
        inputs = TorchTensor.create_from_torch(
            torch.randn(batch_size, seq_len, hidden_size),
            compute
        )
        
        # 模拟权重（包装为TorchTensor）
        # FFN结构: hidden_size -> ffn_dim -> hidden_size
        wi = TorchTensor.create_from_torch(
            torch.randn(ffn_dim, hidden_size),
            compute
        )
        bi = TorchTensor.create_from_torch(
            torch.randn(ffn_dim),
            compute
        )
        wo = TorchTensor.create_from_torch(
            torch.randn(hidden_size, ffn_dim),
            compute
        )
        bo = TorchTensor.create_from_torch(
            torch.randn(hidden_size),
            compute
        )
        w_ln = TorchTensor.create_from_torch(
            torch.randn(hidden_size),
            compute
        )
        b_ln = TorchTensor.create_from_torch(
            torch.randn(hidden_size),
            compute
        )
        
        # 测试不同激活函数
        activation_functions = ["relu", "gelu", "silu"]
        
        for activation_fn in activation_functions:
            print(f"\n测试激活函数: {activation_fn}")
            output = compute.mlp(
                inputs=inputs,
                wi=wi,
                bi=bi,
                wo=wo,
                bo=bo,
                w_ln=w_ln,
                b_ln=b_ln,
                donate=[False] * 6,
                activation_fn=activation_fn
            )
            print(f"  输入形状: {inputs.shape}, 输出形状: {output.shape}")
            
            # 验证输出形状
            assert output.shape == (batch_size, seq_len, hidden_size), f"{activation_fn}输出形状不正确"
            print(f"  ✓ {activation_fn}激活函数测试通过")
        
        print("\n✓ 所有MLP激活函数测试通过!")
        
    except Exception as e:
        print(f"\n✗ MLP激活函数测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

def test_all_qwen3_configs():
    """测试所有qwen-3系列模型配置"""
    print("\n" + "=" * 60)
    print("测试6: 所有qwen-3系列模型配置验证")
    print("=" * 60)
    
    qwen3_models = [
        "qwen-3-8b",
        "qwen-3-72b",
        "qwen-3-405b",
        "qwen-3-72b-moe",
        "qwen-3-128b-moe"
    ]
    
    for model_name in qwen3_models:
        print(f"\n测试模型: {model_name}")
        try:
            config = get_opt_config(model_name)
            print(f"  ✓ 配置加载成功")
            print(f"    - 隐藏层: {config.num_hidden_layers}")
            print(f"    - 隐藏大小: {config.hidden_size}")
            print(f"    - 头数量: {config.n_head}")
            if hasattr(config, 'gqa') and config.gqa:
                print(f"    - GQA: 启用 (n_kv_head={config.n_kv_head})")
            if hasattr(config, 'moe') and config.moe:
                print(f"    - MoE: 启用 (num_experts={config.num_experts}, top_k={config.top_k})")
            print(f"    - 激活函数: {config.activation_fn}")
            
        except Exception as e:
            print(f"  ✗ 配置加载失败: {e}")
            return False
    
    print("\n✓ 所有qwen-3系列模型配置验证通过!")
    return True

def main():
    """运行所有测试"""
    print("\n")
    print("*" * 60)
    print("  FlexGen MoE和GQA实现全面测试")
    print("*" * 60)
    
    tests = [
        ("GQA配置验证", test_gqa_config),
        ("MoE配置验证", test_moe_config),
        ("所有qwen-3系列模型配置", test_all_qwen3_configs),
        ("MLP激活函数", test_mlp_activation_functions),
        ("GQA多头注意力", test_gqa_mha_forward),
        ("MoE前向传播", test_moe_forward),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n✗ 测试 '{test_name}' 运行出错: {e}")
            import traceback
            traceback.print_exc()
            results.append((test_name, False))
    
    # 总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ 通过" if result else "✗ 失败"
        print(f"{test_name:30s} {status}")
    
    print("\n" + "=" * 60)
    print(f"总计: {passed}/{total} 测试通过")
    print("=" * 60)
    
    if passed == total:
        print("\n🎉 所有测试通过! MoE和GQA实现验证成功!")
        return 0
    else:
        print(f"\n⚠️  有 {total - passed} 个测试失败，请检查代码实现。")
        return 1

if __name__ == "__main__":
    sys.exit(main())
