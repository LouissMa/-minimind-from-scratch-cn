# minimind-from-scratch-cn

> 从零复现一个 26M 参数的中文小语言模型，走通 **预训练 → SFT → LoRA → DPO → 蒸馏 → RLHF** 全流程。

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10+-green.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-red.svg)](https://pytorch.org/)

---

## 📌 关于本项目

本项目是我对开源项目 **[MiniMind](https://github.com/jingyaogong/minimind)**（作者 [@jingyaogong](https://github.com/jingyaogong)）的**学习复现**。

我的目标不是「造一个新轮子」，而是**亲手把一个大语言模型从零到一的完整训练链路跑通**，在这个过程中真正理解每个阶段在做什么、为什么这么做、会踩哪些坑。所有原创的技术设计、模型结构、算法实现均归功于原作者，本仓库遵循原项目的 **Apache 2.0** 许可证发布。

**我在复现中做的工作：**
- ✅ 在本地（Windows / RTX 4060 Laptop 8GB 单卡）完整搭建训练环境，记录依赖与踩坑（见 [环境搭建](docs/环境搭建.md)）
- ✅ **从零跑通预训练 → SFT → LoRA → DPO → 蒸馏 → 推理蒸馏 → RLHF 全链路**（均为迷你验证跑，真实 loss 曲线见 [复现日志](docs/复现日志.md)）
- ✅ 从零训练 BPE 分词器（[阶段0](docs/复现日志.md#阶段-0--训练分词器)）
- ✅ 用官方 MiniMind2 权重作教师做**知识蒸馏**、合成演示数据做**推理蒸馏（R1 式 <think>/<answer>）**
- ✅ 自训练 **MiniMind-RM 奖励模型**（dpo 偏好数据），并用它跑通 **GRPO / SPO / PPO** 三种 RLHF 算法
- ✅ **验证推理链路**：用原作者 MiniMind2 权重跑通对话（[对话记录](results/demo_chat_official_weights.md)）
- ✅ 阅读并逐行理解核心代码，整理[**模型架构讲解笔记**](docs/架构讲解.md)（RoPE/RMSNorm/GQA/SwiGLU/MoE）
- 🔲 *（唯一待办）* 在完整数据集上跑完整预训练（约 120 万条，8GB 单卡预计 10+ 小时，详见 [复现日志](docs/复现日志.md) 总结）

### 📊 我的训练 Loss 曲线（真实结果）

| 阶段 | 曲线 | 说明 |
|------|------|------|
| 预训练 | ![迷你预训练Loss](results/pretrain_demo_loss.png) | 8.21 → 5.98 |
| SFT | ![SFT Loss](results/sft_demo_loss.png) | 6.40 → 6.20 |
| LoRA | ![LoRA Loss](results/lora_demo_loss.png) | 6.28 → 5.93 |
| DPO | ![DPO Loss](results/dpo_demo_loss.png) | 0.693 起（≈ln2，实现正确性自检） |
| 知识蒸馏 | ![蒸馏Loss](results/distill_demo_loss.png) | 7.32 → 6.41 |
| 推理蒸馏 | ![推理蒸馏Loss](results/reason_demo_loss.png) | 15.97 → 13.65 |

> 说明：受限于 8GB 笔记本显卡，以上均为**迷你验证跑**（小数据 + 少步数），
> 目的是**验证每个阶段的训练链路跑通、loss 正常下降**，而非产出 SOTA 权重。
> 完整预训练（120 万条、单卡预计 10+ 小时）为唯一未跑的完整规模训练，详见 [复现日志](docs/复现日志.md)。

> 📖 原项目完整的技术文档、原理讲解非常详尽，我已归档在 [`docs/reference/`](docs/reference/) 供参考，强烈建议对照阅读。

---

## 🧠 复现内容概览

MiniMind 是一个极简的类 GPT 结构（Transformer Decoder，支持 RoPE、RMSNorm、可选 MoE），最小版本仅 **25.8M 参数**，可在个人 GPU 上快速训练。完整复现涵盖以下阶段：

| 阶段 | 脚本 | 说明 | 我的复现状态 |
|------|------|------|:---:|
| 训练分词器 | `trainer/train_tokenizer.py` | 从零训练 BPE 分词器 | ✅ |
| 预训练 Pretrain | `trainer/train_pretrain.py` | 学习语言知识 | ✅ 迷你验证跑 |
| 推理 Demo（官方权重） | `scripts/demo_chat.py` | 验证推理链路/对话 | ✅ |
| 监督微调 SFT | `trainer/train_full_sft.py` | 学习对话格式 | ✅ 迷你验证跑 |
| LoRA 微调 | `trainer/train_lora.py` | 参数高效微调 | ✅ 迷你验证跑 |
| 偏好优化 DPO | `trainer/train_dpo.py` | 对齐人类偏好 | ✅ 迷你验证跑 |
| 知识蒸馏 | `trainer/train_distillation.py` | 大模型教小模型（教师=官方 MiniMind2） | ✅ 迷你验证跑 |
| 推理蒸馏 | `trainer/train_reason.py` | 复现 R1 式推理（合成演示数据） | ✅ 迷你验证跑 |
| 奖励模型 RM | `trainer/train_reward_model.py` | 自训练偏好奖励模型 | ✅ |
| 强化学习 | `trainer/train_ppo.py` / `train_grpo.py` / `train_spo.py` | RLHF（用自训练 RM） | ✅ 迷你验证跑 |

> ✅ = 已跑通并记录结果。真实进度与结果见 [复现日志](docs/复现日志.md)。
> ⚠️ 诚实说明：推理蒸馏使用**合成演示数据**（无网络下载 r1_mix），RLHF 使用**自训练的迷你 RM**，
> 均为验证链路跑通，效果不代表真实 R1 蒸馏 / 完整 RLHF 数据的效果。

---

## 🚀 快速开始

### 1. 环境准备
```bash
# 建议 Python 3.10+，创建虚拟环境
python -m venv .venv
# Windows
.venv\Scripts\activate
# 安装依赖
pip install -r requirements.txt
```
详细的环境说明与踩坑记录见 [docs/环境搭建.md](docs/环境搭建.md)。

### 2. 下载数据集
数据集需自行下载后放入 `dataset/` 目录（体积较大，已在 `.gitignore` 中排除）。
下载地址见原项目说明：[dataset/dataset.md](dataset/dataset.md)。

### 3. 预训练（示例命令）
```bash
cd trainer
python train_pretrain.py \
  --data_path ../dataset/pretrain_hq.jsonl \
  --hidden_size 512 --num_hidden_layers 8 \
  --epochs 1 --batch_size 32 --learning_rate 5e-4
```

### 4. 监督微调（示例命令）
```bash
cd trainer
python train_full_sft.py \
  --data_path ../dataset/sft_mini_512.jsonl \
  --from_weight pretrain --epochs 2
```

### 5. 测试对话
```bash
python eval_llm.py            # 命令行对话
python scripts/web_demo.py    # 网页 demo
```

> 完整参数说明请 `python trainer/train_pretrain.py --help` 查看。

---

## 📂 目录结构

```
.
├── model/              # 模型结构（MiniMind / LoRA / 奖励模型）与分词器
├── trainer/            # 各阶段训练脚本（含自写的 train_reward_model.py）
├── dataset/            # 数据加载代码（数据文件需自行下载）
├── scripts/            # 推理服务 / 网页 demo / 模型转换 / 演示数据构建 / 画图
├── eval_llm.py         # 模型评测 / 对话
├── docs/
│   ├── 复现日志.md      # ⭐ 我的逐阶段复现记录（核心）
│   ├── 架构讲解.md      # ⭐ 读源码整理的模型架构笔记（RoPE/GQA/MoE...）
│   ├── 环境搭建.md      # 环境与依赖踩坑
│   └── reference/      # 原作者 README 归档
├── results/            # 我的 loss 曲线 / 训练日志 / 对话样例
├── model_learn_tokenizer/  # 阶段0：本人从零训练的 BPE 分词器
├── requirements.txt
├── LICENSE             # Apache 2.0（沿用原项目）
└── NOTICE              # 基于原项目的修改说明
```

---

## 🙏 致谢与许可

- 原项目：**[MiniMind](https://github.com/jingyaogong/minimind)** by [@jingyaogong](https://github.com/jingyaogong)，本项目的一切模型设计与算法实现均源于此，特此致谢。
- 本项目在 **Apache License 2.0** 下发布，与原项目一致。修改与再分发说明见 [NOTICE](NOTICE)。
- 本仓库为**个人学习复现**用途，不用于任何商业目的。
