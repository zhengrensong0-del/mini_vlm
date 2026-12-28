"""Mini-LLaVA 两阶段训练流水线
  Stage 1 (图文对齐): 冻结 Vision Encoder + LLM，只训 Projector (lr=1e-3)
  Stage 2 (指令微调): 注入手写 LoRA，联合微调 Projector + LoRA (lr=2e-4)
"""
import argparse
import os
import time
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from dataset import RSICDDataset, make_collate_fn
from lora import inject_lora, count_trainable_params
from vlm import MiniVLM


def setup_stage1_params(model: MiniVLM):
    """Stage 1: 冻结整个模型，仅解冻 projector"""
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.projector.parameters():
        p.requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


def setup_stage2_params(model: MiniVLM, r: int = 8, alpha: float = 16.0):
    """Stage 2: 给 LLM 注入 LoRA，同时保持 projector 可训练、vision_encoder 冻结"""
    inject_lora(model.llm, target_names=("q_proj", "v_proj"), r=r, alpha=alpha)
    for p in model.projector.parameters():
        p.requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


@torch.no_grad()
def evaluate(model: MiniVLM, val_loader: DataLoader, device: str) -> float:
    model.eval()
    total_loss, steps = 0.0, 0
    for batch in val_loader:
        pixel_values = batch["pixel_values"].to(device)
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        _, loss = model(pixel_values, input_ids, labels=labels)
        total_loss += loss.item()
        steps += 1
    return total_loss / max(steps, 1)


def train_stage(
    model: MiniVLM,
    trainable_params: list,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: str,
    stage_name: str,
    epochs: int,
    lr: float,
    grad_accum: int,
    writer: SummaryWriter,
    global_step: int = 0,
) -> int:
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    total_opt_steps = max((len(train_loader) // grad_accum) * epochs, 1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps)

    print(f"\n========== 开始 {stage_name} | epochs={epochs}, lr={lr}, grad_accum={grad_accum} ==========")
    count_trainable_params(model)

    for epoch in range(1, epochs + 1):
        model.train()
        model.vision_encoder.eval()  # 冻结的视觉编码器始终保持 eval 模式
        optimizer.zero_grad()
        accum_loss = 0.0
        t0 = time.perf_counter()

        for step, batch in enumerate(train_loader, start=1):
            pixel_values = batch["pixel_values"].to(device)
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            _, loss = model(pixel_values, input_ids, labels=labels)
            (loss / grad_accum).backward()
            accum_loss += loss.item()

            # 攒满 grad_accum 步或到达 epoch 末尾时执行一次真正的权重更新
            if step % grad_accum == 0 or step == len(train_loader):
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0).item()
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                denom = grad_accum if step % grad_accum == 0 else step % grad_accum
                avg_loss = accum_loss / denom
                writer.add_scalar(f"{stage_name}/train_loss", avg_loss, global_step)
                writer.add_scalar(f"{stage_name}/grad_norm", grad_norm, global_step)
                writer.add_scalar(f"{stage_name}/lr", scheduler.get_last_lr()[0], global_step)
                if global_step % 5 == 0 or step == len(train_loader):
                    print(f"[{stage_name}][Ep {epoch}][Step {global_step}] "
                          f"loss={avg_loss:.4f} | grad_norm={grad_norm:.2f} | lr={scheduler.get_last_lr()[0]:.2e}")
                accum_loss = 0.0

        val_loss = evaluate(model, val_loader, device)
        writer.add_scalar(f"{stage_name}/val_loss", val_loss, epoch)
        print(f"---> [{stage_name}] Epoch {epoch} 完成 ({time.perf_counter()-t0:.1f}s) | val_loss={val_loss:.4f}")

    return global_step


def save_trainable_checkpoint(model: MiniVLM, path: str):
    """仅保存可训练参数 (Projector + LoRA)，体积仅 ~4MB"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
    torch.save(state, path)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"Checkpoint 已保存至 {path} ({size_mb:.2f} MB, 共 {len(state)} 个张量)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--siglip_dir", type=str, default="./siglip-base-224")
    parser.add_argument("--qwen_dir", type=str, default="../mini_qwen/qwen2.5-0.5b")
    parser.add_argument("--max_samples", type=int, default=2000, help="0 表示使用全量训练集")
    parser.add_argument("--val_samples", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--stage1_epochs", type=int, default=1)
    parser.add_argument("--stage2_epochs", type=int, default=2)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"使用设备: {device} (bfloat16)")

    max_train = None if args.max_samples == 0 else args.max_samples
    train_ds = RSICDDataset(split="train", max_samples=max_train, siglip_dir=args.siglip_dir, qwen_dir=args.qwen_dir)
    val_ds = RSICDDataset(split="valid", max_samples=args.val_samples, siglip_dir=args.siglip_dir, qwen_dir=args.qwen_dir)
    collate = make_collate_fn(train_ds.tok.pad_token_id)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    model = MiniVLM(siglip_dir=args.siglip_dir, qwen_dir=args.qwen_dir).to(device=device, dtype=torch.bfloat16)
    writer = SummaryWriter(log_dir="./runs/mini_vlm")

    p1 = setup_stage1_params(model)
    gstep = train_stage(model, p1, train_loader, val_loader, device,
                        stage_name="stage1_align", epochs=args.stage1_epochs,
                        lr=1e-3, grad_accum=args.grad_accum, writer=writer)

    p2 = setup_stage2_params(model, r=8, alpha=16.0)
    train_stage(model, p2, train_loader, val_loader, device,
                stage_name="stage2_sft", epochs=args.stage2_epochs,
                lr=2e-4, grad_accum=args.grad_accum, writer=writer, global_step=gstep)

    save_trainable_checkpoint(model, "./checkpoints/mini_vlm_lora.pt")
    writer.close()
