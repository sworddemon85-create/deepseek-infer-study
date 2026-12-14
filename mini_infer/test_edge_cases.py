"""边界条件与回归测试（纯 python 运行，无需 pytest）。"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import DeepSeekMini, DeepseekMoE, MiniConfig  # noqa: E402


def test_routed_scaling_factor_only_scales_routed_experts() -> None:
    """routed_scaling_factor 只应缩放路由专家，不应缩放共享专家。"""
    torch.manual_seed(0)
    cfg1 = MiniConfig(routed_scaling_factor=1.0)
    cfg2 = MiniConfig(routed_scaling_factor=2.5)
    moe1 = DeepseekMoE(cfg1).eval()
    moe2 = DeepseekMoE(cfg2).eval()
    moe2.load_state_dict(moe1.state_dict())

    # 置零路由专家权重，仅保留共享专家，此时两者输出应完全一致
    with torch.no_grad():
        for moe in (moe1, moe2):
            for exp in moe.experts:
                exp.down_proj.weight.zero_()
        x = torch.randn(2, 5, cfg1.hidden_size)
        y1 = moe1(x)
        y2 = moe2(x)
        assert torch.allclose(y1, y2, atol=1e-6), "routed_scaling_factor 不应影响共享专家输出"
    print("PASS  routed_scaling_factor 仅缩放路由专家")


def test_max_seq_len_overflow_raises_value_error() -> None:
    """输入长度超过 max_seq_len 时应抛出明确的 ValueError。"""
    cfg = MiniConfig(max_seq_len=8, num_layers=1)
    model = DeepSeekMini(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (1, 9))
    try:
        with torch.no_grad():
            model.forward(x)
    except ValueError as exc:
        assert "max_seq_len" in str(exc)
    else:
        raise AssertionError("超过 max_seq_len 应抛出 ValueError")
    print("PASS  超过 max_seq_len 抛出明确 ValueError")


def test_step_incremental_matches_forward() -> None:
    """DeepSeekMini.step 增量解码应与整段 forward 一致。"""
    torch.manual_seed(7)
    cfg = MiniConfig(num_layers=2)
    model = DeepSeekMini(cfg).eval()
    tokens = [1, 2, 3, 4]
    with torch.no_grad():
        full_logits, _, _ = model.forward(torch.tensor([tokens]))
        _, c_kv, k_rope = model.forward(torch.tensor([tokens[:-1]]))
        step_logits = model.step(tokens[-1], c_kv, k_rope)
        assert torch.allclose(full_logits[0, -1], step_logits, atol=1e-4)
    print("PASS  DeepSeekMini.step 增量解码一致")


if __name__ == "__main__":
    test_routed_scaling_factor_only_scales_routed_experts()
    test_max_seq_len_overflow_raises_value_error()
    test_step_incremental_matches_forward()
    print("\n全部边界测试通过 (all edge-case tests passed)")
