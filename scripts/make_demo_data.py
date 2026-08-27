"""
构建演示数据集（r1_demo.jsonl / rlaif-mini.jsonl）
====================================================
⚠️ 诚实说明：
    由于当前环境无网络（无法下载原项目的 r1_mix_1024.jsonl 推理数据与 rlaif 数据），
    本脚本基于已有的真实 SFT 数据（sft_demo.jsonl）**构造演示数据**，仅用于
    **验证训练链路跑通**（格式学习），产出模型的推理/对齐能力有限，不代表真实
    R1 蒸馏 / RLHF 数据的效果。

产出：
    dataset/r1_demo.jsonl      —— 推理蒸馏演示数据（assistant 回复包装为
                                   <think>...</think><answer>...</answer> 格式），
                                   取 sft_demo 前 2000 条
    dataset/rlaif-mini.jsonl   —— RLHF 演示数据（RLAIFDataset 格式：conversations 只含
                                   content 字段，末轮为 assistant 回复），取前 300 条

用法：
    python scripts/make_demo_data.py
"""
import json
import os

SRC = '../dataset/sft_demo.jsonl'
R1_OUT = '../dataset/r1_demo.jsonl'
RLAIF_OUT = '../dataset/rlaif-mini.jsonl'
R1_N = 2000
RLAIF_N = 300

THINK_TEMPLATE = (
    "让我逐步分析这个问题。\n"
    "1. 首先明确用户的问题是什么。\n"
    "2. 然后结合已有的知识回忆相关的信息。\n"
    "3. 最后组织语言，给出清晰、准确的回答。"
)


def build_r1(samples):
    """把 assistant 回复包装成 <think>...</think><answer>...</answer> 格式"""
    out = []
    for s in samples:
        conv = s['conversations']
        if not conv:
            continue
        new_conv = []
        for turn in conv:
            turn = dict(turn)
            if turn.get('role') == 'assistant':
                answer = turn['content'].strip()
                turn['content'] = (
                    f"<think>\n{THINK_TEMPLATE}\n</think>\n"
                    f"<answer>\n{answer}\n</answer>"
                )
            new_conv.append(turn)
        out.append({'conversations': new_conv})
    return out


def build_rlaif(samples):
    """转成 RLAIFDataset 格式：conversations = [{content}, {content}, ...]，末轮为 assistant"""
    out = []
    for s in samples:
        conv = s['conversations']
        if len(conv) < 2:
            continue
        # 只保留纯对话（丢弃 system / functions 等特殊轮），保证按奇偶交替 user/assistant
        turns = [t for t in conv if t.get('role') in ('user', 'assistant')]
        if len(turns) < 2 or turns[-1].get('role') != 'assistant':
            continue
        out.append({'conversations': [{'content': t['content']} for t in turns]})
    return out


def main():
    samples = []
    with open(SRC, 'r', encoding='utf-8') as f:
        for line in f:
            samples.append(json.loads(line))
    print(f'源数据 sft_demo.jsonl 共 {len(samples)} 条')

    r1 = build_r1(samples[:R1_N])
    with open(R1_OUT, 'w', encoding='utf-8') as f:
        for s in r1:
            f.write(json.dumps(s, ensure_ascii=False) + '\n')
    print(f'[完成] {R1_OUT} 共 {len(r1)} 条（推理蒸馏演示数据）')

    rlaif = build_rlaif(samples[:RLAIF_N])
    with open(RLAIF_OUT, 'w', encoding='utf-8') as f:
        for s in rlaif:
            f.write(json.dumps(s, ensure_ascii=False) + '\n')
    print(f'[完成] {RLAIF_OUT} 共 {len(rlaif)} 条（RLHF 演示数据）')


if __name__ == '__main__':
    main()
