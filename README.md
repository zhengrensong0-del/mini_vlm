# mini-vlm

基于自研手写语言底座（`Qwen2.5-0.5B`）+ 预训练视觉编码器（`SigLIP-base-patch16-224`），从零搭建并微调的轻量级**遥感多模态视觉语言模型（Mini-LLaVA 架构）**，全流程在单机 Apple M1 Pro (16GB) 上完成训练与验证。

## 架构与核心手写组件

```text
遥感图像 (B, 3, 224, 224) ──> SiglipVisionModel (冻结) ──> (B, 196, 768)
                          ──> VisionProjector (2层MLP) ──> (B, 196, 896) ──┐
                                                                           ├─ cat(dim=1) ──> Qwen2ForCausalLM (+ 手写 LoRA)
用户提问 input_ids (B, T)  ──> embed_tokens             ──> (B, T,   896) ──┘
```

- **纯 PyTorch 手写 LoRA**（[lora.py](lora.py)）：
  - 实现 `LoRALinear`（$y = Wx + \frac{\alpha}{r} B(Ax)$，Kaiming 初始化 $A$ + 全零初始化 $B$，初始化输出误差 `0.0`）
  - 实现推理期零延迟权重合并 `merge_weights()`（合并前后误差 `1.33e-5`）
  - 实现 `inject_lora` 自动遍历替换目标线性层（24 层 `q_proj/v_proj` 仅增加 `540,672` 参数，占 `0.109%`）
- **多模态拼装与训练/推理闭环**（[vlm.py](vlm.py)）：
  - 手写 `VisionProjector`（`768 → 896 → 896` 2 层 MLP）
  - 扩展 `qwen_model.py` 支持 `inputs_embeds` 输入，实现视觉 token 与文本 token 拼接
  - 手写带 `-100` **Label Masking** 与 **Next-Token Shift** 的因果语言建模 Loss
  - 支持带 **KV Cache** 的多模态自回归推理（Prefill 一次性缓存 196 个视觉 token，Decode 每步仅前向 1 个文本 token）
- **遥感数据工程与两阶段微调流水线**（[dataset.py](dataset.py)、[train.py](train.py)）：
  - 基于公开遥感图文数据集 **RSICD**（`arampacha/rsicd`，30 类地物），实现动态右 Padding `collate_fn` 与末尾 `eos_token_id` 拼接
  - 两阶段训练：**Stage 1** 冻结底座仅训 Projector（`0.254%` 参数，`lr=1e-3`）→ **Stage 2** 注入 LoRA 联合微调 Projector + LoRA（`0.345%` 参数，`lr=2e-4`）
  - 集成梯度累积（`batch=2 × accum=8 = 等效 batch 16`）、梯度裁剪（`max_norm=1.0`）、余弦退火学习率、TensorBoard 监控与仅 `3.91 MB` 的轻量增量 Checkpoint 保存

- **多模态 DPO 偏好对齐**（[dpo.py](dpo.py)）：
  - 纯 PyTorch 手写 `compute_seq_logps` 与 `dpo_loss`（隐式 KL 约束 + `-F.logsigmoid` 数值稳定实现）
  - **零双份显存复用技巧**：将 Stage 2 SFT LoRA 通过 `merge_weights()` 合并进底座后注入全新 DPO LoRA，前向时通过 `disable_lora()` 临时置零 `scaling` 充当冻结 `ref_model`，省去第二份 588M 模型显存
  - 构造跨遥感地物类别硬负样本对，初始步验证 `loss = 0.6931 (ln 2), margin = 0.000`，训练后 `loss → 0.57, margin → +0.26, acc → 100%`（增量权重仅 `1.06 MB`）

## 遥感测试集评测结果（[eval_and_chat.py](eval_and_chat.py)）

在 RSICD 未见测试集（随机均衡抽取 20 张跨类别遥感影像）上的对比：

| 实验配置 | 可训练参数量 | BLEU-1 | ROUGE-L |
|---|---|---|---|
| Baseline（未对齐随机 Projector） | 0 | 21.38 | 17.57 |
| 400 样本微调（Stage1 1ep + Stage2 2ep） | 2.03M (0.345%) | 38.88 | 25.00 |
| **2000 样本微调（Stage1 2ep + Stage2 2ep）** | **2.03M (0.345%)** | **60.28 (+38.90)** | **42.49 (+24.92)** |

**典型定性案例（2000 样本微调后，未见测试图）**：
- `airport_50.jpg` → *"Many planes are parked in an airport."*
- `port_60.jpg` → *"Many boats are near a port with many green trees."*
- `playground_51.jpg` → *"a playground is surrounded by several green trees and a road."*
- `pond_57.jpg` → *"a pond is surrounded by many green trees and a road."*

> **数据工程排错记录**：初版实验截取前 400 条样本时，发现测试集输出高度趋同——排查文件名后发现 RSICD 原始存储按地物类别字母排序（前 400 条几乎全为 `airport`/`bareland`）。在截取前增加 `.shuffle(seed=42)` 修复类别偏斜后，模型在 30 类跨场景遥感图上取得了真实泛化效果。
