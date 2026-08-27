"""
训练 MiniMind 奖励模型（Reward Model）
=======================================
在 DPO 偏好数据（dpo.jsonl，含 chosen / rejected 对）上训练一个
MiniMindRewardModel（MiniMindForCausalLM + value_head），目标是让
chosen 回复的得分高于 rejected 回复（pairwise ranking loss）。

产出：
    out/reward_model_512.pth —— 奖励模型权重（供 train_grpo/train_spo/train_ppo 使用）

用法：
    cd trainer
    python train_reward_model.py \
        --data_path ../dataset/dpo.jsonl \
        --from_weight sft_demo --save_weight reward_model \
        --batch_size 8 --epochs 1 --max_seq_len 512
"""
import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import time
import warnings
import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset

from model.model_minimind import MiniMindConfig
from model.model_reward import MiniMindRewardModel
from trainer.trainer_utils import Logger, is_main_process, setup_seed, init_model

warnings.filterwarnings('ignore')


class RewardDataset(Dataset):
    """dpo 偏好数据：返回 chosen / rejected 的 input_ids（各自截断到 max_length）"""

    def __init__(self, jsonl_path, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = load_dataset('json', data_files=jsonl_path, split='train')

    def __len__(self):
        return len(self.samples)

    def _encode(self, messages):
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        return self.tokenizer(text, truncation=True, max_length=self.max_length).input_ids

    def __getitem__(self, index):
        s = self.samples[index]
        chosen = self._encode(s['chosen'])
        rejected = self._encode(s['rejected'])
        return {
            'chosen_ids': torch.tensor(chosen, dtype=torch.long),
            'rejected_ids': torch.tensor(rejected, dtype=torch.long),
        }


def collate_fn(batch):
    pad_id = 0  # <|endoftext|> 即 pad_token_id
    chosen_ids = [b['chosen_ids'] for b in batch]
    rejected_ids = [b['rejected_ids'] for b in batch]
    max_len = max(max(t.numel() for t in chosen_ids), max(t.numel() for t in rejected_ids))
    chosen_pad = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    rejected_pad = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    for i, (c, r) in enumerate(zip(chosen_ids, rejected_ids)):
        chosen_pad[i, :c.numel()] = c
        rejected_pad[i, :r.numel()] = r
    chosen_mask = (chosen_pad != pad_id).long()
    rejected_mask = (rejected_pad != pad_id).long()
    return chosen_pad, chosen_mask, rejected_pad, rejected_mask


def last_value(values, mask):
    """取每个样本最后一个真实 token 位置的值作为整段奖励"""
    last_idx = mask.sum(dim=1) - 1
    batch_idx = torch.arange(values.size(0), device=values.device)
    return values[batch_idx, last_idx]


def main():
    parser = argparse.ArgumentParser(description="MiniMind Reward Model Training")
    parser.add_argument("--save_dir", type=str, default="../out")
    parser.add_argument('--save_weight', default='reward_model', type=str)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--data_path", type=str, default="../dataset/dpo.jsonl")
    parser.add_argument('--hidden_size', default=512, type=int)
    parser.add_argument('--num_hidden_layers', default=8, type=int)
    parser.add_argument('--from_weight', default='sft_demo', type=str, help="奖励模型基于哪个权重初始化（底座热启动）")
    parser.add_argument('--from_rm', default=None, type=str, help="续训：从已有的奖励模型权重继续训练（如 ../out/reward_model_512.pth）")
    args = parser.parse_args()

    setup_seed(42)
    os.makedirs(args.save_dir, exist_ok=True)
    device = args.device
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = torch.cuda.amp.autocast(dtype=dtype) if device.startswith('cuda') else torch.cuda.amp.autocast(enabled=False)

    lm_config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers)
    _, tokenizer = init_model(lm_config, 'none', device=device)  # 仅取 tokenizer
    model = MiniMindRewardModel(lm_config)
    if args.from_rm:
        # 续训模式：从已有 RM 权重继续
        rm_base = torch.load(args.from_rm, map_location=device)
        model.load_state_dict(rm_base, strict=False)
        del rm_base
        Logger(f'续训：加载已有奖励模型权重 {args.from_rm}')
    else:
        # 热启动：加载底座权重（value_head 从随机初始化开始）
        base = torch.load(f'{args.save_dir}/{args.from_weight}_{args.hidden_size}.pth', map_location=device)
        model.load_state_dict(base, strict=False)
        del base
    model = model.to(device)
    Logger(f'奖励模型参数量：{sum(p.numel() for p in model.parameters()) / 1e6:.3f} M')

    train_ds = RewardDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                        collate_fn=collate_fn, pin_memory=True)
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)

    model.train()
    iters = len(loader)
    start_time = time.time()
    for epoch in range(args.epochs):
        for step, (chosen_pad, chosen_mask, rejected_pad, rejected_mask) in enumerate(loader, 1):
            chosen_pad = chosen_pad.to(device)
            rejected_pad = rejected_pad.to(device)
            chosen_mask = chosen_mask.to(device)
            rejected_mask = rejected_mask.to(device)

            with autocast_ctx:
                v_chosen = model(chosen_pad)      # [B, S]
                v_rejected = model(rejected_pad)  # [B, S]
                s_chosen = last_value(v_chosen, chosen_mask)
                s_rejected = last_value(v_rejected, rejected_mask)
                # pairwise ranking：chosen 得分应显著高于 rejected
                loss = -F.logsigmoid(s_chosen - s_rejected).mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if step % args.log_interval == 0 or step == iters:
                with torch.no_grad():
                    acc = ((s_chosen > s_rejected).float().mean().item())
                    margin = (s_chosen - s_rejected).mean().item()
                spend = time.time() - start_time
                eta = spend / step * iters // 60 - spend // 60
                Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {loss.item():.4f}, '
                       f'acc: {acc:.3f}, margin: {margin:.3f}, lr: {args.learning_rate:.2e}, eta: {eta:.0f}min')

        # 保存
        state = {k: v.half().cpu() for k, v in model.state_dict().items()}
        torch.save(state, f'{args.save_dir}/{args.save_weight}_{args.hidden_size}.pth')
        Logger(f'[完成] 奖励模型已保存：{args.save_dir}/{args.save_weight}_{args.hidden_size}.pth')

        # 简单自检：同一条偏好对 chosen 得分 > rejected
        model.eval()
        with torch.no_grad():
            sample = train_ds[0]
            c = sample['chosen_ids'].unsqueeze(0).to(device)
            r = sample['rejected_ids'].unsqueeze(0).to(device)
            sc = model(c)[0, -1].item()
            sr = model(r)[0, -1].item()
            Logger(f'自检样例：chosen={sc:.4f}, rejected={sr:.4f}, chosen>rejected: {sc > sr}')


if __name__ == '__main__':
    main()
