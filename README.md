# mini-vlm

基于自研手写语言底座（`Qwen2.5-0.5B`）+ 预训练视觉编码器（`SigLIP-base-patch16-224`），从零搭建并微调的轻量级**遥感多模态视觉语言模型（Mini-LLaVA 架构）**，完整覆盖 **Stage 1 图文对齐 → Stage 2 手写 LoRA SFT → Stage 3 手写多模态 DPO** 后训练全流程。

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
  - 扩展 `qwen_model.py` 支持 `inputs_embeds` 输入，实现 196 个视觉 token 与文本 token 拼接
  - 手写带 `-100` **Label Masking** 与 **Next-Token Shift** 的因果语言建模 Loss
  - 支持带 **KV Cache** 的多模态自回归推理（Prefill 一次性缓存 196 个视觉 token，Decode 每步仅前向 1 个文本 token）
- **遥感数据工程与三阶段后训练流水线**（[dataset.py](dataset.py)、[train.py](train.py)、[dpo.py](dpo.py)）：
  - 基于公开遥感图文数据集 **RSICD**（`arampacha/rsicd`，8,734 张训练图 / 1,093 张测试图，30 类地物），实现动态右 Padding `collate_fn`
  - **Stage 1（图文对齐）**：冻结底座仅训 Projector（`0.254%` 参数，`lr=1e-3`，`val_loss: 2.62 → 2.58`）
  - **Stage 2（LoRA SFT）**：联合微调 Projector + LoRA（`0.345%` 参数，`lr=2e-4`，`val_loss → 2.48`，权重仅 `3.91 MB`）
  - **Stage 3（多模态 DPO）**：纯 PyTorch 手写 `compute_seq_logps` 与 `dpo_loss`；利用 `merge_weights()` + `disable_lora()` 复用同一份底座充当冻结 `ref_model`，实现**零双份模型显存开销**

## 遥感测试集评测结果（[eval_and_chat.py](eval_and_chat.py)）

在 RSICD 全量训练集（8,734 张图，RTX 5060 Ti 16G）完成训练后，于 **100 张跨 30 类未见测试图** 上的评测对比：

| 阶段 | 可训练参数量 | 验证集 Val Loss | BLEU-1 | ROUGE-L |
|---|---|---|---|---|
| **Baseline（未对齐随机 Projector）** | 0 | — | 14.02 | 11.63 |
| **Stage 2: 全量 SFT（Projector + LoRA）** | **2.03M (0.345%)** | **2.4832** | **59.46 (+45.44)** | **44.72 (+33.09)** |
| Stage 3: 纯 DPO（`lr=5e-5`, 546 steps） | 0.54M (0.092%) | — | 48.67 (-10.79) | 35.27 (-9.45) |

**全量 SFT 典型定性案例（未见测试图）**：
- `airport_50.jpg` → *"several planes are parked near a terminal with a parking lot."*
- `port_60.jpg` → *"many boats are in a port near some buildings and a road."*
- `playground_51.jpg` → *"a playground is surrounded by many green trees and buildings."*
- `pond_57.jpg` → *"some green trees and meadows are around an irregular pond."*

## 工程排错与 Badcase 复盘（实战记录）

1. **数据集按类排序导致的类别偏斜**：初版截取前 400 条样本时发现测试集输出高度趋同，排查文件名发现 RSICD 原始存储按地物类别字母排序（前 400 条几乎全为 `airport`/`bareland`）。在截取前增加 `.shuffle(seed=42)` 修复偏斜后，30 类跨场景泛化效果显著恢复。
2. **DPO 过优化与复读机退化（Reward Hacking / Likelihood Displacement）**：全量 Stage 3 纯 DPO 在 `lr=5e-5` 跑满 546 步后，`dpo/loss` 降至 `0.0729`、`reward_margin` 升至 `+2.63`，但测试集 BLEU-1 从 `59.46` 反而跌至 `48.67`，并出现关键词重复（如 `"ports of port with docks"`）甚至语言串码现象。原因在于跨类离线负样本易被模型学到“堆砌类别关键词”的捷径，同时纯 DPO 在打压负样本时连带破坏了通用语法与 `<|im_end|>` 概率分布。后续优化方向：加入 **SFT NLL 正则项（RPO）**、将 DPO 学习率降至 `5e-6 ~ 1e-5` 并增大 KL 约束 $\beta \in [0.3, 0.5]$、采用 SFT On-policy 硬负样本。
