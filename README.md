# zh-llm-cl：从零训练中文语言模型（MHA baseline vs GQA variant）

课程《计算语言学》大作业代码。从随机初始化训练两个约 92M/84M 参数的 decoder-only
Transformer（各 5B tokens），比较 MHA 基准与 GQA 变体（10 Q 头 / 2 共享 KV 头）在
语言建模（BPB）与中文理解（CLUE / FewCLUE / ZhoBLiMP / 人工续写）上的差异。

- 基准模型：MHA，10 头 × 64 维，**91,686,016** 参数（`configs/baseline.yaml`）
- 变体模型：GQA，10 Q 头 / 2 KV 头 / 每头 64 维，**83,821,696** 参数（`configs/gqa.yaml`）
- 两模型除 `n_kv_head` 外配置完全相同：12 层、hidden 640、FFN 640→2688→640 GELU
  （无 bias）、Pre-RMSNorm + QK-Norm（eps=1e-6）、RoPE（theta=1e6）、词表 24,000
  （输入/输出 embedding 不共享）、seq 1024、全局 batch 64 序列（65,536 tokens/step）、
  AdamW(0.9, 0.95, eps=1e-8)，矩阵 wd=0.1，峰值 LR 1e-3 → cosine → 1e-4（前 1%
  warmup）、BF16 混合精度、dropout 0、梯度裁剪 1.0、seed 42。

## 环境依赖

- Python ≥ 3.9，PyTorch ≥ 2.0（建议 ≥ 2.5：SDPA `enable_gqa=True` 路径；
  旧版本自动走 `repeat_interleave` 数学等价回退，已单测验证）
- `pip install -r requirements.txt`（torch、numpy、pyyaml、sentencepiece）
- 无需 flash-attn：注意力用 `torch.nn.functional.scaled_dot_product_attention`
  （causal mask + GQA），跨平台（AutoDL 任意镜像）最稳。

## 数据获取与校验

课程统一发放数据包 `zh-baseline-5b-data`（清华云盘），与本仓库同级放置：

```
MyCode/
├── zh-llm-cl/            # 本仓库
└── zh-baseline-5b-data/  # 数据包（repo 内相对路径 ../zh-baseline-5b-data）
```

```
cd zh-baseline-5b-data && sha256sum -c SHA256SUMS
```

用到：`pretrain/train5b.bin`（uint16 LE memmap，5B tokens）、
`pretrain/global_order5b.npy`（固定训练顺序，seed=42 全排列，不得重排）、
`eval/bpb/*.json`、`eval/benchmarks/tasks.json`（全部评测数据内联）、
`tokenizer/tokenizer.model`（冻结版，用于比对）、`tokenizer/train.txt`（自训语料）。

## 复现命令

```bash
# 0) 单元冒烟（CPU 可跑，21 项断言：模型/训练/生成/KV-cache/数据边界规则）
python scripts/smoke_test.py
python scripts/count_params.py configs/baseline.yaml   # 91,686,016
python scripts/count_params.py configs/gqa.yaml        # 83,821,696

# 1) tokenizer 自训 + 与冻结版比对（P1）
python tokenizer/train_tokenizer.py --input ../zh-baseline-5b-data/tokenizer/train.txt
python tokenizer/check_tokenizer.py                     # -> tokenizer/check_report.json

# 2) 吞吐测速（P5，预热 + 计时，不存大 ckpt）
python -m src.train --config configs/baseline.yaml --bench-only --bench-steps 100

# 3) 正式训练（P6/P7，两模型同 seed、同数据顺序、同超参）
python -m src.train --config configs/baseline.yaml --max-tokens 5_000_000_000 \
    --out runs/baseline --save-every 5000 --eval-every 1000
python -m src.train --config configs/gqa.yaml --max-tokens 5_000_000_000 \
    --out runs/gqa --save-every 5000 --eval-every 1000
# 断点续训：末尾加 --resume（从 runs/<name>/ckpt.pt 恢复模型/优化器/step/loader 位置）

# 4) 评测（P8，FP32 + TF32 off，内置）
python -m src.eval_bpb --ckpt runs/baseline/ckpt.pt --out results/bpb_baseline.json
python -m src.eval_bpb --ckpt runs/gqa/ckpt.pt      --out results/bpb_gqa.json
python -m src.eval_bench --ckpt runs/baseline/ckpt.pt --out results/bench_baseline.json
python -m src.eval_bench --ckpt runs/gqa/ckpt.pt      --out results/bench_gqa.json

# 5) 人工续写（≥5 个前缀，两模型完全同 prompt/参数/seed）
python -m src.sample --ckpt runs/baseline/ckpt.pt --prompts-file scripts/prompts.txt \
    --temperature 0.65 --top-p 0.95 --repetition-penalty 1.1 --max-new-tokens 128 \
    --seed 42 > results/samples_baseline.txt
python -m src.sample --ckpt runs/gqa/ckpt.pt --prompts-file scripts/prompts.txt \
    --temperature 0.65 --top-p 0.95 --repetition-penalty 1.1 --max-new-tokens 128 \
    --seed 42 > results/samples_gqa.txt

# 6) 结果总表（markdown，贴入报告）
python scripts/summarize.py --bpb results/bpb_baseline.json results/bpb_gqa.json \
    --bench results/bench_baseline.json results/bench_gqa.json
```

训练产物：`runs/<name>/ckpt.pt`（滚动 checkpoint）+ `runs/<name>/metrics.jsonl`
（step-wise loss 与周期性 fineweb2_dev BPB，即 valid BPB 曲线）；训练结束时打印
峰值显存（`torch.cuda.max_memory_allocated`）。

## 与 nanochat 参考代码的借鉴与改动清单

参考来源：nanochat（https://github.com/karpathy/nanochat）的 `gpt.py` 与
`scripts/base_train.py`（本地副本：`../CL_final/gpt.py`、`../CL_final/base_train.py`）。
本仓库为按作业统一配置的独立实现，逐项对照：

| 模块 | nanochat 原实现 | 本仓库实现 |
|---|---|---|
| 注意力 | GQA 可配 + FA3 内核 | 借鉴 `CausalSelfAttention` 骨架与 Q/KV 头映射；FA3 → SDPA（`enable_gqa` 或等价回退）；去掉 value embedding / ve_gate |
| QK-Norm | 无参数 RMSNorm，q,k×1.2 | eps=1e-6 无参数 RMSNorm，去掉 ×1.2 缩放（以对齐参数量为准） |
| RoPE | theta=1e5、转置约定、半维切分 | 借鉴 `apply_rotary_emb` 与预计算缓存布局，改 theta=1e6 |
| MLP | relu²、4×n_embd | 重写为 GELU、640→2688→640、无 bias |
| Norm 位置 | 含 embedding 后 norm 等 | Pre-RMSNorm（`x + attn(norm(x)); x + mlp(norm(x))`） |
| 滑动窗口 | SSSL 窗口 | 全注意力，无窗口逻辑 |
| smear/x0/backout/softcap 等技巧 | 有 | 全部去除 |
| 优化器 | MuonAdamW | 自写单 AdamW：矩阵参数 wd=0.1、Norm/标量 wd=0、betas (0.9,0.95) |
| LR 调度 | warmup + 常数 + 线性 warmdown | warmup 1% + cosine 1e-3 → 1e-4 |
| 初始化 | 异构 uniform/zeros | 统一 N(0,0.02)；注意力输出投影与 FFN 降维投影 N(0,0.02/√24) |
| 数据 | 在线分词 bestfit loader | 自写 `data.py`：uint16 LE memmap + global_order 固定顺序 + BOS(全局位置0)/-100(EOF后)/越界 clamp 规则 |
| 训练循环 | DDP、FP8、wandb、CORE | 单卡、BF16 autocast、本地 JSONL 日志 |
| loss | softcap、ignore_index=-1 | fp32 CE、ignore_index=-100（按数据包协议） |
| 借鉴保留 | `Linear` master-fp32 权重思路、RoPE 缓存布局、EMA loss、tokens/s、ckpt 元数据、loader 状态保存/恢复 | — |

模型实现修复说明：SDPA 要求 `(B, H, T, D)` 布局而模块激活为 `(B, T, H, D)`，
前向中显式 transpose；KV-cache 按 `(B, H_kv, T, D)` 存储与拼接；KV-cache prefill
与全量 forward 的 logits 一致性已在 `scripts/smoke_test.py` 断言（atol 1e-4）。

## 仓库结构

```
zh-llm-cl/
├── README.md / requirements.txt
├── configs/{baseline,gqa}.yaml
├── tokenizer/{train_tokenizer.py, check_tokenizer.py}
├── src/{model.py, data.py, common.py, train.py, eval_bpb.py, eval_bench.py, sample.py}
├── scripts/{smoke_test.py, count_params.py, summarize.py, prompts.txt}
├── logs/    # 训练日志、valid BPB 曲线数据（云端训练后回填）
└── results/ # BPB / bench / sample 输出 JSON/文本 + summary_table.md（回填）
```

## 公平比较与评测口径

- 两模型：同 seed(42)、同训练数据与顺序（global_order5b.npy）、同 tokenizer、
  同 5B tokens、同全局 batch、同优化器与调度、同评测方法与 prompt。
- BPB = Σ ln(next-token loss) / (ln2 × Σ UTF-8 bytes)；dev 用于观察曲线，test 仅最终报告。
- CLUE 按 protocol.json 零样本：分类/填空/选择题用候选后缀（未归一化对数似然，无 EOS）；
  zhoblimp 用 SLLN-LP α=0.5（平局判错）；chid 组级无重复指派（位掩码 DP 精确最优）；
  cmrc2018/drcd greedy 48 tokens 报 EM/F1。
- 评测一律 FP32 + `torch.backends.cuda.matmul.allow_tf32=False`；评测集不参与训练/调参。
