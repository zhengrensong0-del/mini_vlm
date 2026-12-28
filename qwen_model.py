"""纯 PyTorch 手写 Qwen2 架构（RMSNorm + RoPE + GQA + SwiGLU + KV Cache）
符号约定: B=batch, T=本次输入长度, S=缓存+本次总长度, D=896, Hq=14, Hkv=2, hd=64
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- 1. RMSNorm
class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x):  # (B, T, D) -> (B, T, D)
        input_dtype = x.dtype
        x = x.to(torch.float32)  # 先升 fp32 算归一化，防止 fp16/bf16 溢出
        x = x * torch.rsqrt(torch.mean(x ** 2, -1, keepdim=True) + self.eps)
        return self.weight * x.to(input_dtype)


# ---------------------------------------------------------------- 2. RoPE
def rotate_half(x):  # (..., hd) -> (..., hd)
    """前后两半配对旋转: [x1, x2] -> [-x2, x1]（与 HF Qwen2/Llama 权重一致）"""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def build_rope_cache(head_dim, max_pos, theta):
    """预计算所有位置的 cos, sin 表，形状均为 (max_pos, hd)"""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))  # (hd/2,)
    freqs = torch.outer(torch.arange(max_pos).float(), inv_freq)                   # (max_pos, hd/2)
    emb = torch.cat([freqs, freqs], dim=-1)                                        # (max_pos, hd)
    return torch.cos(emb), torch.sin(emb)


def apply_rotary_pos_emb(q, k, cos, sin):
    """q: (B, Hq, T, hd), k: (B, Hkv, T, hd), cos/sin: (1, 1, T, hd)"""
    q_out = q * cos + rotate_half(q) * sin
    k_out = k * cos + rotate_half(k) * sin
    return q_out, k_out


# ---------------------------------------------------------------- 3. Attention (GQA + KV Cache)
class Qwen2Attention(nn.Module):
    def __init__(self, hidden_size, num_heads, num_kv_heads):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        # Qwen2 特点: QKV 带 bias，O 不带 bias
        self.q_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(num_heads * self.head_dim, hidden_size, bias=False)

    def forward(self, x, cos, sin, past_kv=None):
        """x: (B, T, D); cos/sin: (1, 1, T, hd); past_kv: (k, v) 各 (B, Hkv, S_past, hd)"""
        B, T, _ = x.shape

        # 1. 线性投影 + 拆头 -> (B, H, T, hd)
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # 2. RoPE（只作用于 q, k，不作用于 v）
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # 3. 拼接并保存 KV Cache（存的是 repeat 之前的 2 头版本，节省显存）
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        new_kv = (k, v)
        S = k.shape[2]  # 总序列长度 = S_past + T

        # 4. GQA: 每组连续复制 (Hq // Hkv = 7) 次，扩展到 14 头
        k = torch.repeat_interleave(k, self.num_heads // self.num_kv_heads, dim=1)
        v = torch.repeat_interleave(v, self.num_heads // self.num_kv_heads, dim=1)

        # 5. Scaled Dot-Product Attention + 因果掩码
        scores = (q @ k.transpose(-1, -2)) / (self.head_dim ** 0.5)  # (B, Hq, T, S)
        # Prefill (T=S) 时为上三角屏蔽未来；Decode (T=1) 时 diagonal=S 不屏蔽任何位置
        mask = torch.ones(T, S, device=scores.device).triu(diagonal=S - T + 1).bool()
        scores = scores.masked_fill(mask, -torch.inf)

        # 6. 加权汇总 + 拼头 + 输出投影
        attn = torch.softmax(scores, dim=-1) @ v                     # (B, Hq, T, hd)
        out = attn.transpose(1, 2).reshape(B, T, self.num_heads * self.head_dim)
        return self.o_proj(out), new_kv


# ---------------------------------------------------------------- 4. MLP (SwiGLU)
class Qwen2MLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# ---------------------------------------------------------------- 5. DecoderLayer (Pre-LN)
class Qwen2DecoderLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.self_attn = Qwen2Attention(cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads)
        self.mlp = Qwen2MLP(cfg.hidden_size, cfg.intermediate_size)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x, cos, sin, past_kv=None):
        attn_out, new_kv = self.self_attn(self.input_layernorm(x), cos, sin, past_kv)
        h = x + attn_out
        out = h + self.mlp(self.post_attention_layernorm(h))
        return out, new_kv


# ---------------------------------------------------------------- 6. 完整模型
class Qwen2Model(nn.Module):
    """主干网络，对应权重中的 'model.*' 前缀"""
    def __init__(self, cfg):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([Qwen2DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        cos, sin = build_rope_cache(
            cfg.hidden_size // cfg.num_attention_heads,
            cfg.max_position_embeddings,
            cfg.rope_theta,
        )
        # persistent=False: 不计入 state_dict，确保 strict=True 加载官方权重时不报错
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, input_ids=None, position_ids=None, past_key_values=None, inputs_embeds=None):
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        cos = self.cos[position_ids][None, None].to(x.dtype)  # (1, 1, T, hd)
        sin = self.sin[position_ids][None, None].to(x.dtype)
        new_past = []

        for i, layer in enumerate(self.layers):
            past_kv_i = None if past_key_values is None else past_key_values[i]
            x, kv = layer(x, cos, sin, past_kv_i)
            new_past.append(kv)

        return self.norm(x), new_past


class Qwen2ForCausalLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.model = Qwen2Model(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids=None, past_key_values=None, inputs_embeds=None):
        if inputs_embeds is not None:
            B, T, _ = inputs_embeds.shape
            device = inputs_embeds.device
        else:
            B, T = input_ids.shape
            device = input_ids.device

        start = 0 if past_key_values is None else past_key_values[0][0].shape[2]
        position_ids = torch.arange(start, start + T, device=device)
        hidden, new_past = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
        )
        logits = self.lm_head(hidden)
        return logits, new_past
