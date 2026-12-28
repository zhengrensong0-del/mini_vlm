"""遥感图文数据集 (RSICD) + Label Masking + 动态右 Padding Collate"""
import random
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer, SiglipImageProcessorPil

PROMPT_TEXT = "Describe this remote sensing image concisely."


class RSICDDataset(Dataset):
    def __init__(self, split: str = "train", max_samples: int | None = None,
                 siglip_dir: str = "./siglip-base-224",
                 qwen_dir: str = "../mini_qwen/qwen2.5-0.5b"):
        ds = load_dataset("arampacha/rsicd", split=split)
        # RSICD 按地物类别字母排序，截取子集前必须 shuffle 以保证 30 类分布均衡
        if max_samples is not None:
            ds = ds.shuffle(seed=42).select(range(min(max_samples, len(ds))))
        self.ds = ds
        self.split = split

        self.img_processor = SiglipImageProcessorPil.from_pretrained(siglip_dir)
        self.tok = AutoTokenizer.from_pretrained(qwen_dir)

        messages = [{"role": "user", "content": PROMPT_TEXT}]
        prompt_str = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        self.prompt_ids = self.tok(prompt_str, add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]
        image = item["image"].convert("RGB")
        captions = item["captions"]
        caption = random.choice(captions) if self.split == "train" else captions[0]

        pixel_values = self.img_processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)
        answer_ids = self.tok(caption, add_special_tokens=False).input_ids + [self.tok.eos_token_id]

        # Label Masking: prompt 部分填 -100，仅对回答 + 停止符计算 Loss
        input_ids = self.prompt_ids + answer_ids
        labels = [-100] * len(self.prompt_ids) + answer_ids

        return {
            "pixel_values": pixel_values,
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def make_collate_fn(pad_id: int):
    """动态右 Padding: 仅 pad 到本 batch 最大长度，labels 右侧用 -100 补齐"""
    def collate_fn(batch):
        pixel_values = torch.stack([b["pixel_values"] for b in batch])
        max_len = max(len(b["input_ids"]) for b in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)

        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            input_ids[i, :L] = b["input_ids"]
            labels[i, :L] = b["labels"]

        return {"pixel_values": pixel_values, "input_ids": input_ids, "labels": labels}

    return collate_fn


if __name__ == "__main__":
    ds = RSICDDataset(split="train", max_samples=16)
    loader = DataLoader(ds, batch_size=4, shuffle=True, collate_fn=make_collate_fn(ds.tok.pad_token_id))
    batch = next(iter(loader))
    print("pixel_values:", batch["pixel_values"].shape)
    print("input_ids   :", batch["input_ids"].shape)
    print("labels      :", batch["labels"].shape)
    valid_ids = [t for t in batch["labels"][0].tolist() if t != -100]
    print("第 0 条样本实际算 Loss 的文本:", repr(ds.tok.decode(valid_ids)))
