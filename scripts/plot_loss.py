import json
import matplotlib.pyplot as plt

# ===== 读数据:metrics.jsonl 里每 50 步一条 {"step","loss","lr","tokens",...} =====
steps, losses = [], []
with open("/root/zh-llm-cl/runs/baseline/metrics.jsonl", encoding="utf-8") as f:
    for line in f:
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:      # 容忍训练中被追加写的半行
            continue
        if "loss" in rec:                 # 只取训练记录(bpb_dev 记录没有 loss 键,自动跳过)
            steps.append(rec["step"])
            losses.append(rec["loss"])

# ===== 滑动平均(w 条记录 ≈ w*50 步),loss 是单步值所以原始曲线很抖 =====
w = 51
smooth = [sum(losses[max(0, i - w + 1): i + 1]) / (i - max(0, i - w + 1) + 1)
          for i in range(len(losses))]

plt.figure(figsize=(8, 4.5))
plt.plot(steps, losses, alpha=0.3, lw=0.8, label="raw")
plt.plot(steps, smooth, lw=2, label=f"rolling mean ({w} recs)")
plt.xlabel("step")
plt.ylabel("train loss (nats/token)")
plt.title("baseline training loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("baseline_loss.png", dpi=200)
plt.show()
