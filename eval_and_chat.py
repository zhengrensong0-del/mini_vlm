"""阶段 4: 微调前后遥感看图说话效果对比 + 自动化指标评测 (BLEU-1 / ROUGE-L)
在完全未见过的 RSICD test 集上对比:
  1. 微调前 (未对齐的随机 Projector)
  2. 微调后 (加载 3.91MB 的 Projector + LoRA checkpoint)
"""
from collections import Counter
import torch
from dataset import RSICDDataset
from lora import inject_lora
from vlm import MiniVLM


def tokenize_words(text: str) -> list[str]:
    return [w.strip(".,!?;:\"'()").lower() for w in text.split() if w.strip(".,!?;:\"'()")]


def bleu1_score(pred: str, refs: list[str]) -> float:
    """多参考句 BLEU-1 (unigram clipped precision + brevity penalty)"""
    p_toks = tokenize_words(pred)
    if not p_toks:
        return 0.0
    p_cnt = Counter(p_toks)
    max_ref_cnt = Counter()
    for r in refs:
        r_cnt = Counter(tokenize_words(r))
        for w, c in r_cnt.items():
            max_ref_cnt[w] = max(max_ref_cnt[w], c)
    clipped = sum(min(c, max_ref_cnt[w]) for w, c in p_cnt.items())
    precision = clipped / len(p_toks)
    ref_lens = [len(tokenize_words(r)) for r in refs]
    closest_len = min(ref_lens, key=lambda rl: (abs(rl - len(p_toks)), rl))
    bp = 1.0 if len(p_toks) >= closest_len else float(torch.exp(torch.tensor(1.0 - closest_len / len(p_toks))))
    return bp * precision


def rouge_l_f1(pred: str, refs: list[str]) -> float:
    """多参考句 ROUGE-L F1 (取与 5 条参考描述的最大值)"""
    p = tokenize_words(pred)
    if not p:
        return 0.0

    def lcs(a, b):
        dp = [0] * (len(b) + 1)
        for x in a:
            prev = 0
            for j, y in enumerate(b, 1):
                cur = dp[j]
                dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
                prev = cur
        return dp[-1]

    best = 0.0
    for r in refs:
        rt = tokenize_words(r)
        if not rt:
            continue
        l = lcs(p, rt)
        prec, rec = l / len(p), l / len(rt)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        best = max(best, f1)
    return best


def run_eval(model: MiniVLM, test_ds: RSICDDataset, device: str, label: str, show_n: int = 5):
    model.eval()
    prompt_ids = torch.tensor([test_ds.prompt_ids], dtype=torch.long, device=device)
    eos_id = test_ds.tok.eos_token_id

    preds, b1_list, rl_list = [], [], []
    for i in range(len(test_ds)):
        item = test_ds.ds[i]
        image = item["image"].convert("RGB")
        refs = item["captions"]
        pixel_values = test_ds.img_processor(images=image, return_tensors="pt")["pixel_values"].to(device)

        out_ids = model.generate(pixel_values, prompt_ids, eos_id=eos_id, max_new_tokens=40)
        pred_text = test_ds.tok.decode(out_ids, skip_special_tokens=True).strip()
        preds.append(pred_text)
        b1_list.append(bleu1_score(pred_text, refs))
        rl_list.append(rouge_l_f1(pred_text, refs))

        if i < show_n:
            print(f"\n[{label} | Test #{i} | {item['filename']}]")
            print(f"  参考描述: {refs[0]}")
            print(f"  模型输出: {pred_text}")

    avg_b1 = sum(b1_list) / len(b1_list)
    avg_rl = sum(rl_list) / len(rl_list)
    print(f"\n>>> [{label}] ({len(test_ds)} 张测试图) BLEU-1: {avg_b1*100:.2f} | ROUGE-L: {avg_rl*100:.2f}\n")
    return avg_b1, avg_rl


if __name__ == "__main__":
    import argparse
    import os
    from dpo import merge_all_lora

    parser = argparse.ArgumentParser()
    parser.add_argument("--siglip_dir", type=str, default="./siglip-base-224")
    parser.add_argument("--qwen_dir", type=str, default="../mini_qwen/qwen2.5-0.5b")
    parser.add_argument("--sft_ckpt", type=str, default="./checkpoints/mini_vlm_lora.pt")
    parser.add_argument("--dpo_ckpt", type=str, default="./checkpoints/mini_vlm_dpo_lora.pt")
    parser.add_argument("--test_samples", type=int, default=20, help="0 表示全量 1093 张测试图")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    max_test = None if args.test_samples == 0 else args.test_samples
    test_ds = RSICDDataset(split="test", max_samples=max_test, siglip_dir=args.siglip_dir, qwen_dir=args.qwen_dir)

    # 1. 微调前 (未对齐的随机 Projector)
    print("================ 1. 微调前 (Baseline) ================")
    model = MiniVLM(siglip_dir=args.siglip_dir, qwen_dir=args.qwen_dir).to(device=device, dtype=torch.bfloat16)
    b1_before, rl_before = run_eval(model, test_ds, device, label="微调前", show_n=5)

    # 2. Stage 2 SFT (Projector + LoRA)
    print("================ 2. Stage 2 SFT (Projector + LoRA) ================")
    inject_lora(model.llm, target_names=("q_proj", "v_proj"), r=8, alpha=16.0)
    ckpt = torch.load(args.sft_ckpt, map_location=device, weights_only=True)
    _, unexpected = model.load_state_dict(ckpt, strict=False)
    assert len(unexpected) == 0, f"存在未匹配的权重 key: {unexpected}"
    b1_sft, rl_sft = run_eval(model, test_ds, device, label="SFT", show_n=5)

    # 3. Stage 3 SFT + DPO (若存在 DPO checkpoint 则自动评测)
    b1_dpo, rl_dpo = None, None
    if os.path.exists(args.dpo_ckpt):
        print("================ 3. Stage 3 SFT + DPO ================")
        merge_all_lora(model)
        inject_lora(model.llm, target_names=("q_proj", "v_proj"), r=8, alpha=16.0)
        dpo_ckpt = torch.load(args.dpo_ckpt, map_location=device, weights_only=True)
        _, unexpected = model.load_state_dict(dpo_ckpt, strict=False)
        assert len(unexpected) == 0, f"存在未匹配的 DPO 权重 key: {unexpected}"
        b1_dpo, rl_dpo = run_eval(model, test_ds, device, label="SFT+DPO", show_n=5)

    print("================ 最终对比汇总 ================")
    print(f"Baseline -> SFT    | BLEU-1: {b1_before*100:.2f} -> {b1_sft*100:.2f} (+{(b1_sft-b1_before)*100:.2f}) | ROUGE-L: {rl_before*100:.2f} -> {rl_sft*100:.2f}")
    if b1_dpo is not None:
        print(f"SFT      -> DPO    | BLEU-1: {b1_sft*100:.2f} -> {b1_dpo*100:.2f} ({(b1_dpo-b1_sft)*100:+.2f}) | ROUGE-L: {rl_sft*100:.2f} -> {rl_dpo*100:.2f}")
