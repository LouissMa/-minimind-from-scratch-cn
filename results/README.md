# results

存放我复现过程中的产出（真实训练日志与曲线，详见 [../docs/复现日志.md](../docs/复现日志.md)）：

## 训练日志
- `pretrain_demo.log` / `sft_demo.log` / `lora_demo.log` / `dpo_demo.log` —— 预训练 / SFT / LoRA / DPO 迷你验证跑
- `distill_demo.log` —— 知识蒸馏迷你验证跑（教师=官方 MiniMind2 768 / 学生=512）
- `reason_demo.log` + `reason_demo2.log` —— 推理蒸馏迷你验证跑（1 + 2 轮续训）
- `reward_model_train.log` + `reward_model_train2.log` —— 自训练奖励模型（3 epoch 完整日志）
- `grpo_demo.log` / `spo_demo.log` / `ppo_demo.log` —— RLHF（GRPO / SPO / PPO）迷你验证跑
- `tokenizer_train.log` / `tokenizer_eval.log` —— 分词器训练与校验
- `demo_chat_official_weights.md` —— 官方 MiniMind2 权重的对话 Demo（非本人训练成果）

## Loss 曲线
- `pretrain_demo_loss.png` / `sft_demo_loss.png` / `lora_demo_loss.png` / `dpo_demo_loss.png`
- `distill_demo_loss.png` / `reason_demo_loss.png`
- `grpo_demo_reward.png` / `spo_demo_reward.png` / `ppo_demo_reward.png`（+ `_policy_loss.png`）

这些文件会在 [../docs/复现日志.md](../docs/复现日志.md) 中被引用。
