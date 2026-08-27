"""
从 RLHF 训练日志（GRPO/SPO/PPO）解析 Reward / Policy Loss 并绘制曲线
====================================================================
用法：
    python scripts/plot_rlhf.py <日志文件> <输出图片前缀> [标题]
示例：
    python scripts/plot_rlhf.py results/grpo_demo.log results/grpo_demo "GRPO 迷你验证跑"
输出：
    <前缀>_reward.png / <前缀>_policy_loss.png
"""
import re
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

# 匹配形如: Epoch:[1/1](5/300), Actor Loss: 0.3123, ..., Reward: 0.4567, ...
STEP_PATTERN = re.compile(r"\((\d+)/(\d+)\)")
REWARD_PATTERN = re.compile(r"Reward:\s*(-?[0-9.]+)")
LOSS_PATTERN = re.compile(r"Actor Loss:\s*(-?[0-9.]+)")
KL_PATTERN = re.compile(r"KL:\s*(-?[0-9.]+)")


def plot_metric(steps, values, ylabel, title, out_path, color):
    if not values:
        print(f"[跳过] {out_path} 无数据")
        return
    plt.figure(figsize=(9, 5))
    plt.plot(steps, values, color=color, linewidth=1.6)
    plt.scatter(steps, values, color=color, s=12, zorder=3)
    plt.xlabel("训练步数 (step)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    print(f"[完成] {out_path}（{len(values)} 个点，{values[0]:.3f} -> {values[-1]:.3f}）")


def main():
    log_path = sys.argv[1] if len(sys.argv) > 1 else "results/grpo_demo.log"
    out_prefix = sys.argv[2] if len(sys.argv) > 2 else "results/grpo_demo"
    title = sys.argv[3] if len(sys.argv) > 3 else "RLHF 迷你验证跑"

    steps, rewards, losses, kls = [], [], [], []
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = STEP_PATTERN.search(line)
            if not m:
                continue
            steps.append(int(m.group(1)))
            mr = REWARD_PATTERN.search(line)
            ml = LOSS_PATTERN.search(line)
            mk = KL_PATTERN.search(line)
            rewards.append(float(mr.group(1)) if mr else None)
            losses.append(float(ml.group(1)) if ml else None)
            kls.append(float(mk.group(1)) if mk else None)

    if not steps:
        print(f"[警告] 未从 {log_path} 解析到任何数据")
        sys.exit(1)

    valid = [(s, r) for s, r in zip(steps, rewards) if r is not None]
    if valid:
        plot_metric([v[0] for v in valid], [v[1] for v in valid], "Reward",
                    f"{title} - 平均奖励", f"{out_prefix}_reward.png", "#2563eb")
    valid = [(s, l) for s, l in zip(steps, losses) if l is not None]
    if valid:
        plot_metric([v[0] for v in valid], [v[1] for v in valid], "Policy Loss",
                    f"{title} - 策略损失", f"{out_prefix}_policy_loss.png", "#dc2626")
    valid = [(s, k) for s, k in zip(steps, kls) if k is not None]
    if valid:
        plot_metric([v[0] for v in valid], [v[1] for v in valid], "KL",
                    f"{title} - 相对参考模型 KL", f"{out_prefix}_kl.png", "#16a34a")


if __name__ == "__main__":
    main()
