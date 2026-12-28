"""纯 PyTorch 从零手写 LoRA (Low-Rank Adaptation)
核心公式: y = Wx + (alpha / r) * B(A(x))
"""
import math
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base_layer
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        for p in self.base.parameters():
            p.requires_grad = False

        device, dtype = base_layer.weight.device, base_layer.weight.dtype
        self.lora_A = nn.Linear(base_layer.in_features, r, bias=False, device=device, dtype=dtype)
        self.lora_B = nn.Linear(r, base_layer.out_features, bias=False, device=device, dtype=dtype)

        # A 用 Kaiming 初始化，B 全 0 初始化（保证训练第 0 步输出与原模型完全一致）
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        return self.base(x) + self.scaling * self.lora_B(self.lora_A(x))

    @torch.no_grad()
    def merge_weights(self) -> nn.Linear:
        """推理合并权重: W_new = W + (alpha / r) * (W_B @ W_A)，做到零额外延迟"""
        self.base.weight += self.scaling * (self.lora_B.weight @ self.lora_A.weight)
        return self.base


def inject_lora(model: nn.Module, target_names=("q_proj", "v_proj"), r: int = 8, alpha: float = 16.0):
    """冻结整个 model，并将目标 nn.Linear 替换为 LoRALinear"""
    for p in model.parameters():
        p.requires_grad = False

    for _, module in model.named_modules():
        for child_name, child in list(module.named_children()):
            if child_name in target_names and isinstance(child, nn.Linear):
                setattr(module, child_name, LoRALinear(child, r=r, alpha=alpha))

    return model


def count_trainable_params(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数: {total:,} | 可训练参数: {trainable:,} ({100 * trainable / total:.3f}%)")
    return trainable, total


if __name__ == "__main__":
    import json
    from types import SimpleNamespace
    from qwen_model import Qwen2ForCausalLM

    torch.manual_seed(0)
    base = nn.Linear(896, 896)
    x = torch.randn(1, 5, 896)
    y_orig = base(x).detach()
    lora_layer = LoRALinear(base, r=8, alpha=16.0)
    print("初始化最大误差 (期望 0.0):", (lora_layer(x) - y_orig).abs().max().item())

    nn.init.normal_(lora_layer.lora_B.weight)
    y_before_merge = lora_layer(x).detach()
    merged = lora_layer.merge_weights()
    print("合并权重误差 (期望 <1e-5):", (merged(x) - y_before_merge).abs().max().item())

    cfg = SimpleNamespace(**json.load(open("../mini_qwen/qwen2.5-0.5b/config.json")))
    model = Qwen2ForCausalLM(cfg)
    inject_lora(model, target_names=("q_proj", "v_proj"), r=8, alpha=16.0)
    count_trainable_params(model)
