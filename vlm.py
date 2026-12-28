"""Mini-LLaVA 多模态大模型组装
架构:
  图像 (B, 3, 224, 224) -> SiglipVisionModel (冻结) -> (B, 196, 768)
                        -> VisionProjector (2层MLP) -> (B, 196, 896) ──┐
                                                                        ├─ cat(dim=1) -> Qwen2ForCausalLM
  文本 input_ids (B, T) -> embed_tokens             -> (B, T,   896) ──┘
"""
import json
from types import SimpleNamespace
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import SiglipVisionModel
from qwen_model import Qwen2ForCausalLM


class VisionProjector(nn.Module):
    """LLaVA-1.5 风格 2 层 MLP 投影层: 768 -> 896 -> 896"""
    def __init__(self, vision_dim: int = 768, llm_dim: int = 896):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vision_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )

    def forward(self, x):  # (B, 196, 768) -> (B, 196, 896)
        return self.net(x)


class MiniVLM(nn.Module):
    def __init__(self, siglip_dir: str = "./siglip-base-224", qwen_dir: str = "../mini_qwen/qwen2.5-0.5b"):
        super().__init__()
        # 1. 视觉编码器（全程冻结）
        self.vision_encoder = SiglipVisionModel.from_pretrained(siglip_dir).eval()
        for p in self.vision_encoder.parameters():
            p.requires_grad = False
        vision_dim = self.vision_encoder.config.hidden_size  # 768

        # 2. 手写 Qwen2.5-0.5B 语言底座（加载官方权重）
        cfg = SimpleNamespace(**json.load(open(f"{qwen_dir}/config.json")))
        self.llm = Qwen2ForCausalLM(cfg)
        weights = load_file(f"{qwen_dir}/model.safetensors")
        weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
        self.llm.load_state_dict(weights, strict=True)

        # 3. 跨模态投影层
        self.projector = VisionProjector(vision_dim=vision_dim, llm_dim=cfg.hidden_size)

    def encode_image(self, pixel_values):
        """(B, 3, 224, 224) -> (B, 196, 896)"""
        with torch.no_grad():
            vision_feat = self.vision_encoder(pixel_values=pixel_values).last_hidden_state
            vision_feat = vision_feat.to(self.projector.net[0].weight.dtype)
        return self.projector(vision_feat)

    def forward(self, pixel_values, input_ids, labels=None):
        """前向传播并可选计算带 Label Masking 的因果语言建模 Loss"""
        visual_embeds = self.encode_image(pixel_values)                 # (B, 196, 896)
        text_embeds = self.llm.model.embed_tokens(input_ids)            # (B, T_text, 896)
        inputs_embeds = torch.cat([visual_embeds, text_embeds], dim=1)  # (B, 196+T_text, 896)
        logits, _ = self.llm(inputs_embeds=inputs_embeds)               # (B, 196+T_text, vocab)

        loss = None
        if labels is not None:
            B, num_vis = visual_embeds.shape[0], visual_embeds.shape[1]
            vis_labels = torch.full((B, num_vis), -100, dtype=labels.dtype, device=labels.device)
            full_labels = torch.cat([vis_labels, labels], dim=1)        # (B, 196+T_text)

            # Next-Token Shift: 第 i 个位置预测第 i+1 个词
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = full_labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, pixel_values, input_ids, eos_id, max_new_tokens=64):
        """带 KV Cache 的多模态自回归推理 (Greedy Decoding)"""
        # Prefill: 图像 + prompt 一次性编码，196 个视觉 token 缓存进 past_kv
        visual_embeds = self.encode_image(pixel_values)
        text_embeds = self.llm.model.embed_tokens(input_ids)
        inputs_embeds = torch.cat([visual_embeds, text_embeds], dim=1)
        logits, past_kv = self.llm(inputs_embeds=inputs_embeds)
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)

        # Decode: 每步仅喂 1 个新文本 token，复用视觉 + 历史文本的 KV Cache
        generated = []
        for _ in range(max_new_tokens):
            token_id = next_token.item()
            if token_id == eos_id:
                break
            generated.append(token_id)
            logits, past_kv = self.llm(input_ids=next_token, past_key_values=past_kv)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        return generated


if __name__ == "__main__":
    model = MiniVLM(siglip_dir="./siglip-base-224", qwen_dir="../mini_qwen/qwen2.5-0.5b")
    pixel_values = torch.randn(1, 3, 224, 224)
    input_ids = torch.randint(0, 1000, (1, 10))
    labels = input_ids.clone()
    labels[:, :5] = -100

    logits, loss = model(pixel_values, input_ids, labels=labels)
    print("logits 形状:", logits.shape, "| loss:", loss.item())
    loss.backward()
    print("projector 梯度非空:", model.projector.net[0].weight.grad is not None)
    print("vision_encoder 冻结无梯度:", all(p.grad is None for p in model.vision_encoder.parameters()))

    out_ids = model.generate(pixel_values, input_ids[:, :5], eos_id=151645, max_new_tokens=10)
    print("生成 token 数:", len(out_ids), out_ids)
