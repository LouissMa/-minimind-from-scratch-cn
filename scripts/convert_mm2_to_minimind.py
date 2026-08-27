"""
将官方 MiniMind2 权重（Llama 架构）转换为本仓库 MiniMind 权重格式
===================================================================
用途：
    知识蒸馏（train_distillation.py）需要把「教师模型」加载进 MiniMindForCausalLM。
    MiniMind2（hidden=768, layers=16, vocab=6400）的参数命名与
    model/model_minimind.py 中的 MiniMindForCausalLM 完全一致
    （model.embed_tokens / layers.*.self_attn.{q,k,v,o}_proj / mlp.{gate,up,down}_proj ...），
    因此可以直接把官方权重存成 out/minimind2_768.pth，供 init_model(from_weight='minimind2') 加载。

⚠️ 诚实声明：MiniMind2 权重为**原作者 jingyaogong 发布**，这里只是做格式转换，
   用于充当蒸馏教师（大模型教小模型），不是本人训练的成果。

用法：
    python scripts/convert_mm2_to_minimind.py
输出：
    out/minimind2_768.pth（fp16，MiniMind 格式）
"""
import os
import sys

__package__ = "scripts"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from transformers import AutoModelForCausalLM

MM2_DIR = '../MiniMind2'
OUT_PATH = '../out/minimind2_768.pth'


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    print(f'[1/2] 加载官方 MiniMind2 权重（{MM2_DIR}）...')
    model = AutoModelForCausalLM.from_pretrained(MM2_DIR, torch_dtype=torch.float16)
    state_dict = model.state_dict()
    n_params = sum(v.numel() for v in state_dict.values()) / 1e6
    print(f'      参数量：{n_params:.1f} M，共 {len(state_dict)} 个张量')

    # 校验关键张量名与本仓库 MiniMindForCausalLM 一致
    expected_prefixes = [
        'model.embed_tokens.weight', 'model.norm.weight', 'lm_head.weight',
        'model.layers.0.input_layernorm.weight', 'model.layers.0.post_attention_layernorm.weight',
        'model.layers.0.self_attn.q_proj.weight', 'model.layers.0.mlp.gate_proj.weight',
    ]
    missing = [k for k in expected_prefixes if k not in state_dict]
    if missing:
        raise RuntimeError(f'MiniMind2 权重缺少预期键：{missing}，与 MiniMindForCausalLM 结构不兼容')

    print(f'[2/2] 保存为 MiniMind 格式：{OUT_PATH}')
    torch.save({k: v.contiguous().half().cpu() for k, v in state_dict.items()}, OUT_PATH)
    print(f'[完成] 教师权重已就绪，可用 --from_teacher_weight minimind2 加载。')


if __name__ == '__main__':
    main()
