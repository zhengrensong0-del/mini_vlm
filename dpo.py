"""阶段 3: 纯 PyTorch 手写多模态 DPO (Direct Preference Optimization) 去幻觉对齐
核心公式:
  L_DPO = -log sigmoid( beta * [ (log_pi(y_w) - log_ref(y_w)) - (log_pi(y_l) - log_ref(y_l)) ] )
工程亮点:
  - 零双份显存开销: 先把 Stage 2 的 SFT LoRA 合并回底座，再注入新 DPO LoRA；
    前向时临时关闭 LoRA (scaling=0) 即为冻结的 ref_model，完全省去第二份模型显存
  - 跨类别硬负样本构造: chosen = 当前遥感图真实描述，rejected = 其他地物类别的错误描述
"""
import argparse
from contextlib import contextmanager
import os
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from datasets import load_dataset
from transformers import AutoTokenizer, SiglipImageProcessorPil
from dataset import PROMPT_TEXT
from lora import LoRALinear, inject_lora, count_trainable_params
from vlm import MiniVLM


def merge_all_lora(model: nn.Module):
    """把模型里所有 LoRALinear 合并回原生 nn.Linear"""
    for _, module in model.named_modules():
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, child_name, child.merge_weights())


@contextmanager
def disable_lora(model: nn.Module):
    """临时关闭所有 LoRA 分支（scaling=0），复用同一份底座作为冻结的 ref_model"""
    saved = []
    for m in model.modules():
        if isinstance(m, LoRALinear):
            saved.append((m, m.scaling))
            m.scaling = 0.0
    try:
        yield
    finally:
        for m, s in saved:
            m.scaling = s


class RSICDDPODataset(Dataset):
    """多模态偏好数据集: 每条样本包含 (图像, chosen 好描述, rejected 跨类别错误描述)"""
    def __init__(self, split: str = "train", max_samples: int | None = 64,
                 siglip_dir: str = "./siglip-base-224",
                 qwen_dir: str = "../mini_qwen/qwen2.5-0.5b"):
        ds = load_dataset("arampacha/rsicd", split=split)
        if max_samples is not None:
            ds = ds.shuffle(seed=42).select(range(min(max_samples, len(ds))))
        self.ds = ds
        self.img_processor = SiglipImageProcessorPil.from_pretrained(siglip_dir)
        self.tok = AutoTokenizer.from_pretrained(qwen_dir)

        messages = [{"role": "user", "content": PROMPT_TEXT}]
        prompt_str = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        self.prompt_ids = self.tok(prompt_str, add_special_tokens=False).input_ids
        self.categories = [os.path.basename(fn).split("_")[0] for fn in self.ds["filename"]]

    def __len__(self):
        return len(self.ds)

    def _encode_pair(self, caption: str):
        ans_ids = self.tok(caption, add_special_tokens=False).input_ids + [self.tok.eos_token_id]
        input_ids = self.prompt_ids + ans_ids
        labels = [-100] * len(self.prompt_ids) + ans_ids
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)

    def __getitem__(self, idx):
        item = self.ds[idx]
        image = item["image"].convert("RGB")
        pixel_values = self.img_processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)

        chosen_cap = random.choice(item["captions"])
        cur_cat = self.categories[idx]
        neg_idx = random.randrange(len(self.ds))
        for _ in range(10):
            if self.categories[neg_idx] != cur_cat:
                break
            neg_idx = random.randrange(len(self.ds))
        rejected_cap = random.choice(self.ds[neg_idx]["captions"])

        chosen_ids, chosen_labels = self._encode_pair(chosen_cap)
        rejected_ids, rejected_labels = self._encode_pair(rejected_cap)
        return {
            "pixel_values": pixel_values,
            "chosen_ids": chosen_ids,
            "chosen_labels": chosen_labels,
            "rejected_ids": rejected_ids,
            "rejected_labels": rejected_labels,
        }


def make_dpo_collate_fn(pad_id: int):
    def _pad(seqs, val):
        max_len = max(len(s) for s in seqs)
        out = torch.full((len(seqs), max_len), val, dtype=torch.long)
        for i, s in enumerate(seqs):
            out[i, :len(s)] = s
        return out

    def collate_fn(batch):
        return {
            "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
            "chosen_ids": _pad([b["chosen_ids"] for b in batch], pad_id),
            "chosen_labels": _pad([b["chosen_labels"] for b in batch], -100),
            "rejected_ids": _pad([b["rejected_ids"] for b in batch], pad_id),
            "rejected_labels": _pad([b["rejected_labels"] for b in batch], -100),
        }
    return collate_fn


def compute_seq_logps(logits: torch.Tensor, labels: torch.Tensor, num_vis: int = 196) -> torch.Tensor:
    """计算每条样本回答部分的序列对数概率总和: sum_{t in answer} log P(y_t | x, y_<t)"""
    B = labels.shape[0]
    vis_labels = torch.full((B, num_vis), -100, dtype=labels.dtype, device=labels.device)
    full_labels = torch.cat([vis_labels, labels], dim=1)

    shift_logits = logits[:, :-1, :].float()  # 转 float32 保 log_softmax 数值稳定
    shift_labels = full_labels[:, 1:]

    log_probs = F.log_softmax(shift_logits, dim=-1)
    mask = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)   # 避免 -100 在 gather 时下标越界
    token_logps = torch.gather(log_probs, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    return (token_logps * mask).sum(dim=-1)


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
):
    """计算 DPO Loss 及隐式奖励 (chosen_rewards, rejected_rewards)"""
    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
    margin = chosen_rewards - rejected_rewards
    loss = -F.logsigmoid(margin).mean()
    return loss, chosen_rewards.detach(), rejected_rewards.detach()


def train_dpo(args):
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"使用设备: {device} (bfloat16) | DPO beta={args.beta}")

    # 1. 加载 Stage 2 训好的 SFT 权重，合并旧 LoRA 后作为冻结 ref_model，再注入新 DPO LoRA
    model = MiniVLM(siglip_dir=args.siglip_dir, qwen_dir=args.qwen_dir).to(device=device, dtype=torch.bfloat16)
    inject_lora(model.llm, target_names=("q_proj", "v_proj"), r=8, alpha=16.0)
    sft_ckpt = torch.load(args.sft_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(sft_ckpt, strict=False)
    merge_all_lora(model)

    inject_lora(model.llm, target_names=("q_proj", "v_proj"), r=8, alpha=16.0)
    for p in model.projector.parameters():
        p.requires_grad_(False)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    count_trainable_params(model)

    # 2. 数据与优化器
    max_n = None if args.max_samples == 0 else args.max_samples
    ds = RSICDDPODataset(split="train", max_samples=max_n, siglip_dir=args.siglip_dir, qwen_dir=args.qwen_dir)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        collate_fn=make_dpo_collate_fn(ds.tok.pad_token_id))
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    writer = SummaryWriter(log_dir="./runs/mini_vlm_dpo")

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.vision_encoder.eval()
        optimizer.zero_grad()
        t0 = time.perf_counter()

        for step, batch in enumerate(loader, start=1):
            pv = batch["pixel_values"].to(device)
            c_ids, c_lbl = batch["chosen_ids"].to(device), batch["chosen_labels"].to(device)
            r_ids, r_lbl = batch["rejected_ids"].to(device), batch["rejected_labels"].to(device)

            with torch.no_grad(), disable_lora(model):
                ref_c_logits, _ = model(pv, c_ids)
                ref_r_logits, _ = model(pv, r_ids)
                ref_c_logps = compute_seq_logps(ref_c_logits, c_lbl)
                ref_r_logps = compute_seq_logps(ref_r_logits, r_lbl)

            pol_c_logits, _ = model(pv, c_ids)
            pol_r_logits, _ = model(pv, r_ids)
            pol_c_logps = compute_seq_logps(pol_c_logits, c_lbl)
            pol_r_logps = compute_seq_logps(pol_r_logits, r_lbl)

            loss, c_rew, r_rew = dpo_loss(pol_c_logps, pol_r_logps, ref_c_logps, ref_r_logps, beta=args.beta)
            (loss / args.grad_accum).backward()

            if step % args.grad_accum == 0 or step == len(loader):
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0).item()
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

                margin = (c_rew - r_rew).mean().item()
                acc = (c_rew > r_rew).float().mean().item()
                writer.add_scalar("dpo/loss", loss.item(), global_step)
                writer.add_scalar("dpo/reward_margin", margin, global_step)
                writer.add_scalar("dpo/reward_acc", acc, global_step)
                if global_step % 5 == 0 or step == len(loader) or global_step == 1:
                    print(f"[DPO][Ep {epoch}][Step {global_step}] "
                          f"loss={loss.item():.4f} | margin={margin:+.3f} | acc={acc*100:.0f}% | grad={grad_norm:.2f}")

        print(f"---> [DPO] Epoch {epoch} 完成 ({time.perf_counter()-t0:.1f}s)")

    os.makedirs("./checkpoints", exist_ok=True)
    dpo_path = "./checkpoints/mini_vlm_dpo_lora.pt"
    state = {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
    torch.save(state, dpo_path)
    print(f"DPO LoRA 权重已保存至 {dpo_path} ({os.path.getsize(dpo_path)/(1024*1024):.2f} MB)")
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--siglip_dir", type=str, default="./siglip-base-224")
    parser.add_argument("--qwen_dir", type=str, default="../mini_qwen/qwen2.5-0.5b")
    parser.add_argument("--sft_ckpt", type=str, default="./checkpoints/mini_vlm_lora.pt")
    parser.add_argument("--max_samples", type=int, default=32, help="Mac 本地调试用 32; 4090 全量用 0")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    args = parser.parse_args()
    train_dpo(args)
