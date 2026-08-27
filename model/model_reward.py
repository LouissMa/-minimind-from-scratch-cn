"""
MiniMind 奖励模型（Reward Model）
==================================
在 MiniMindForCausalLM 底座上加一个 value_head（Linear(hidden, 1)），
对输入序列的每个位置输出一个标量奖励；取「最后一个真实 token」的值
作为整段回复的奖励分数。

- 训练：trainer/train_reward_model.py（在 dpo 偏好数据上做 pairwise ranking）
- 推理：兼容原项目 reward_model.get_score(tokenizer, messages) -> float 接口，
  供 train_grpo.py / train_spo.py / train_ppo.py 使用。
"""
import torch
from torch import nn

from model.model_minimind import MiniMindForCausalLM, MiniMindConfig


class MiniMindRewardModel(MiniMindForCausalLM):
    def __init__(self, config: MiniMindConfig):
        super().__init__(config)
        self.value_head = nn.Linear(config.hidden_size, 1)

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        hidden_states = self.model.norm(outputs[0])
        values = self.value_head(hidden_states).squeeze(-1)  # [B, S]
        return values

    @torch.no_grad()
    def get_score(self, tokenizer, messages, max_length=1024, scale=3.0):
        """给定对话 messages（list[{role, content}]），返回标量奖励。

        用 tanh 把原始打分压缩到 (-scale, scale) 区间——原始 logits 尺度可能很大
        （未归一化的 value），直接 clamp 会导致大量样本饱和在同一极值、失去区分度；
        tanh 在保留排序关系的同时避免饱和。
        """
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        enc = tokenizer(text, truncation=True, max_length=max_length, return_tensors='pt')
        input_ids = enc['input_ids'].to(next(self.parameters()).device)
        values = self.forward(input_ids=input_ids)  # [1, S]
        raw = values[0, -1].item()
        return scale * float(torch.tanh(torch.tensor(raw / scale)))
