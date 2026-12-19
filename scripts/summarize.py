"""Aggregate eval_bpb / eval_bench outputs into the report result table.

Usage:
  python scripts/summarize.py \
      --bpb results/bpb_baseline.json results/bpb_gqa.json \
      --bench results/bench_baseline.json results/bench_gqa.json \
      --params 91686016 83821696 --tokens 5000000000 5000000000 \
      --hours 5.3 5.2 --tps 343 350 \
      --out results/summary.md

Prints (and with --out also writes) the markdown comparison table required
by the assignment: per-metric rows with 基准 / 变体 / 差值 columns. CLUE
平均准确率 averages only accuracy-type metrics (accuracy / group_accuracy),
excluding EM/F1, which get dedicated rows for cmrc2018/drcd. A second table
breaks ZhoBLiMP down per phenomenon (requires the by_phenomenon field from
the updated eval_bench.py).
"""
import argparse
import glob
import json
import os


def load_json(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"找不到结果文件: {os.path.abspath(path)}\n"
            "  - 请在项目根目录(zh-llm-cl/)下运行,或改用绝对路径;\n"
            "  - 命令行里的通配符(如 results/bench_*.json)不会被 shell 展开,\n"
            "    请显式写出两个文件名(baseline 与 variant)。")
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def expand_pair(pair):
    """Allow glob patterns in --bpb/--bench; return exactly two paths."""
    if not any(ch in p for p in pair for ch in "*?["):
        return list(pair)
    files = []
    for p in pair:
        if any(ch in p for ch in "*?["):
            hit = sorted(glob.glob(p))
            if not hit:
                raise FileNotFoundError(f"通配符 {p} 未匹配到任何文件")
            files.extend(hit)
        else:
            files.append(p)
    if len(files) != 2:
        raise SystemExit(
            f"--bpb/--bench 展开后应恰好得到 2 个文件 (baseline, variant),"
            f"实际得到 {len(files)} 个: {files}")
    return files


def load_bench(path):
    """eval_bench.py 输出 {"results": {...}, "predictions": {...}};
    兼容旧格式(任务字典直接在顶层)。BPB json(扁平数值 dict)会报清晰错误。"""
    d = load_json(path)
    if isinstance(d, dict) and isinstance(d.get("results"), dict):
        return d["results"]
    if isinstance(d, dict) and d and all(isinstance(v, dict) for v in d.values()):
        print(f"[warn] {path}: 顶层无 'results',按旧格式(顶层即任务字典)解析")
        return d
    keys = ", ".join(list(d)[:8]) if isinstance(d, dict) else type(d).__name__
    raise SystemExit(
        f"{path} 不是 bench 结果文件(顶层键: {keys})。\n"
        "  --bench 需要的是 src/eval_bench.py --out 生成的 json(含 'results'),\n"
        "  BPB 数值在 bpb_*.json 里,应传给 --bpb。")


def suite_means(results):
    """Split per-task results into suite buckets.

    Returns (clue, fewclue, zho, emf1, zho_res): accuracy lists for CLUE and
    FewCLUE (accuracy-type metrics only), the zhoblimp (name, accuracy) list,
    (name, em, f1) tuples for reading-generation tasks, and the raw zhoblimp
    result entries for the per-phenomenon table."""
    clue, fewclue, zho, emf1, zho_res = [], [], [], [], {}
    for name, r in results.items():
        kind = r.get("kind")
        acc = r.get("accuracy", r.get("group_accuracy"))
        if kind == "reading_generation":
            emf1.append((name, r.get("em"), r.get("f1")))
            continue
        if kind == "minimal_pairs":
            if "accuracy" not in r:
                print(f"[warn] {name}: minimal_pairs 条目缺 accuracy,已跳过")
                continue
            zho.append((name, r["accuracy"]))
            zho_res[name] = r
            continue
        if acc is None:
            continue  # unlabeled diagnostics / no score -> NA
        if name.startswith("fewclue/"):
            fewclue.append((name, acc))
        else:
            clue.append((name, acc))
    return clue, fewclue, zho, emf1, zho_res


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def find_task(emf1, key):
    for name, em, f1 in emf1:
        if key in name:
            return name, em, f1
    return None, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bpb", nargs=2, metavar=("BASELINE", "VARIANT"))
    ap.add_argument("--bench", nargs=2, metavar=("BASELINE", "VARIANT"))
    ap.add_argument("--params", nargs=2, type=int,
                    default=[91686016, 83821696])
    ap.add_argument("--tokens", nargs=2, type=int,
                    default=[5000000000, 5000000000])
    ap.add_argument("--hours", nargs=2, type=float, default=[None, None])
    ap.add_argument("--tps", nargs=2, type=float, default=[None, None])
    ap.add_argument("--out", default=None, help="also write the markdown here")
    args = ap.parse_args()

    bpb_a, bpb_b = {}, {}
    if args.bpb:
        p1, p2 = expand_pair(args.bpb)
        bpb_a, bpb_b = load_json(p1), load_json(p2)
        for tag, p, d in (("baseline", p1, bpb_a), ("variant", p2, bpb_b)):
            missing = [k for k in ("fineweb2_dev", "fineweb2_test",
                                   "wikipedia_dev", "wikipedia_test",
                                   "mean_dev", "mean_test") if k not in d]
            if missing:
                print(f"[warn] --bpb {tag}: {p} 缺少字段 {missing};"
                      "该文件可能不是 eval_bpb.py 的输出,对应 BPB 行将显示 '-'")
    bench_a, bench_b = {}, {}
    if args.bench:
        p1, p2 = expand_pair(args.bench)
        bench_a, bench_b = load_bench(p1), load_bench(p2)
    clue_a, fc_a, zho_a, emf1_a, zres_a = suite_means(bench_a)
    clue_b, fc_b, zho_b, emf1_b, zres_b = suite_means(bench_b)

    def mean(pairs):
        return sum(v for _, v in pairs) / len(pairs) if pairs else None

    lines = []

    def emit(s=""):
        print(s)
        lines.append(s)

    rows = [
        ("实际模型参数量", args.params[0], args.params[1]),
        ("训练 token 数", args.tokens[0], args.tokens[1]),
        ("训练卡时 (h)", args.hours[0], args.hours[1]),
        ("训练吞吐 tokens/s", args.tps[0], args.tps[1]),
        ("FineWeb2 dev BPB ↓", bpb_a.get("fineweb2_dev"),
         bpb_b.get("fineweb2_dev")),
        ("FineWeb2 test BPB ↓", bpb_a.get("fineweb2_test"),
         bpb_b.get("fineweb2_test")),
        ("Wikipedia dev BPB ↓", bpb_a.get("wikipedia_dev"),
         bpb_b.get("wikipedia_dev")),
        ("Wikipedia test BPB ↓", bpb_a.get("wikipedia_test"),
         bpb_b.get("wikipedia_test")),
        ("dev BPB 均值 ↓", bpb_a.get("mean_dev"), bpb_b.get("mean_dev")),
        ("test BPB 均值 ↓", bpb_a.get("mean_test"), bpb_b.get("mean_test")),
        ("CLUE 平均准确率 ↑", mean(clue_a), mean(clue_b)),
        ("FewCLUE 九项平均准确率 ↑", mean(fc_a), mean(fc_b)),
        ("ZhoBLiMP 总体准确率 ↑", mean(zho_a), mean(zho_b)),
    ]
    for key in ("cmrc2018", "drcd"):
        name, em_a, f1_a = find_task(emf1_a, key)
        _, em_b, f1_b = find_task(emf1_b, key)
        if em_a is not None or em_b is not None:
            label = name or key
            rows.append((f"{label} EM ↑", em_a, em_b))
            rows.append((f"{label} F1 ↑", f1_a, f1_b))

    emit("| 指标 | 基准模型 (MHA) | 变体模型 (GQA) | 变体−基准 |")
    emit("|---|---|---|---|")
    for name, a, b in rows:
        diff = None
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            diff = b - a
        emit(f"| {name} | {fmt(a)} | {fmt(b)} | {fmt(diff)} |")

    # Per-phenomenon ZhoBLiMP table.
    ph_a, ph_b = {}, {}
    for r in zres_a.values():
        ph_a.update(r.get("by_phenomenon", {}))
    for r in zres_b.values():
        ph_b.update(r.get("by_phenomenon", {}))
    emit()
    emit("## ZhoBLiMP 分现象准确率")
    keys = sorted(set(ph_a) | set(ph_b))
    if keys:
        emit("| 现象 | n | 基准 acc | 变体 acc | 变体−基准 |")
        emit("|---|---|---|---|---|")
        for k in keys:
            ea = ph_a.get(k, {}).get("accuracy")
            eb_ = ph_b.get(k, {}).get("accuracy")
            n = (ph_a.get(k) or ph_b.get(k) or {}).get("n")
            d = None if ea is None or eb_ is None else eb_ - ea
            emit(f"| {k} | {n if n is not None else '-'} | "
                 f"{fmt(ea)} | {fmt(eb_)} | {fmt(d)} |")
    else:
        emit("（bench 结果中无 by_phenomenon 字段：请同步更新后的 "
             "src/eval_bench.py 并重跑 zhoblimp 任务）")

    emit()
    for title, pairs in (("CLUE 子任务", clue_a), ("CLUE 子任务(变体)", clue_b),
                         ("FewCLUE 子任务", fc_a), ("FewCLUE 子任务(变体)", fc_b),
                         ("ZhoBLiMP 总体", zho_a), ("ZhoBLiMP 总体(变体)", zho_b)):
        for name, v in pairs:
            emit(f"{title}\t{name}\t{v:.4f}")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
