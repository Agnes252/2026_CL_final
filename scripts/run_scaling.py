#!/usr/bin/env python
"""Scaling experiment driver: smaller MHA/GQA pairs + the existing 92M runs.

Question: does the MHA->GQA quality/efficiency trade-off stay consistent at
smaller model scales? Two extra paired scales are trained from scratch on the
same GPU as the main runs; the 92M pair is reused (zero extra cost):

  S1  d=320 (5 heads), L=6,  FFN 320->1344->320, n_kv 5 -> 1 (5:1, same as main)
      MHA 22,983,488 / GQA 22,000,448 params, 1.25B tokens
  S2  d=384 (6 heads), L=11, FFN 384->1600->384, n_kv 6 -> 1 (6:1, 6 heads are
      not divisible by 5, so 1 KV head is the grouping closest to 5:1)
      MHA 38,447,104 / GQA 35,743,744 params, 2.1B tokens
  92M d=640 (10 heads), L=12, FFN 640->2688->640, n_kv 10 -> 2 (5:1)
      main runs (5B tokens), reused as the largest scale point

tokens/param ~= 54.5 at every scale (= 5B / 91.7M of the main run). All other
hyper-parameters (batch 64x1024 = 65,536 tokens/step, AdamW, 1% warmup +
cosine 1e-3 -> 1e-4, seed 42, same prefix of the global_order5b.npy stream)
are identical to the main runs; model configs live in configs/scale_*.yaml.

Time budget: default 8 h wall clock for train + eval, enforced by a guard that
skips lower-priority work when the projection exceeds the budget. Estimates
use the measured main-run anchors (~9 h baseline / ~7 h GQA at 92M @ 5B):
train ~5.0 h + in-train overhead ~0.4 h + eval ~1.2-1.6 h. The eval keeps BPB
(all four sets) + ZhoBLiMP + discriminative CLUE/FewCLUE and skips the
sequential generation tasks (cmrc2018/drcd): at 92M both models score EM=0
and row-by-row greedy decoding is the slowest part of the suite.

Usage:
  python scripts/run_scaling.py --plan                # plan + time estimates
  python scripts/run_scaling.py --check               # param-count check (formula + torch meta)
  python scripts/run_scaling.py --phase all           # guarded pipeline (default)
  python scripts/run_scaling.py --main-eval           # fast re-eval of the reused 92M runs + summary
  python scripts/run_scaling.py --summary-only        # rebuild results/scale/scaling_summary from existing jsons
  python scripts/run_scaling.py --phase train|eval    # single phase
  python scripts/run_scaling.py --with-token-axis     # optional S1@0.5B pair (+~1.3 h)
  python scripts/run_scaling.py --budget-hours 6 --dry-run --keep-going
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

HEAD_DIM = 64
VOCAB = 24000
SEQ_LEN = 1024
TOTAL_BATCH = 64
TOKENS_PER_STEP = TOTAL_BATCH * SEQ_LEN  # 65,536

# Measured anchors from the main 5B-token runs on the training GPU:
#   baseline MHA 91,686,016 params, 5B tokens in ~9.0 h; GQA 83,821,696, ~7.0 h.
STEP_S_92M_MHA = 9.0 * 3600 * TOKENS_PER_STEP / 5_000_000_000   # ~0.4246 s/step
STEP_S_84M_GQA = 7.0 * 3600 * TOKENS_PER_STEP / 5_000_000_000   # ~0.3302 s/step
FIXED_STEP_S = 0.06           # assumed per-step overhead independent of size
PARAMS_92M_MHA = 91_686_016
PARAMS_84M_GQA = 83_821_696
EVAL_MIN_PER_MODEL = 20.0     # rough: BPB 4 sets + ZhoBLiMP + discriminative

SIZES = [
    {"name": "s1", "n_layer": 6, "n_embd": 320, "n_head": 5,
     "ffn_hidden": 1344, "tokens": 1_250_000_000},
    {"name": "s2", "n_layer": 11, "n_embd": 384, "n_head": 6,
     "ffn_hidden": 1600, "tokens": 2_100_000_000},
]


def expected_params(n_layer, n_embd, n_head, n_kv_head, head_dim, ffn_hidden,
                    vocab_size):
    """Exact parameter count of src.model.GPT (untied embeddings, QK-Norm with
    per head-dim weights, no biases) -- mirrors scripts/count_params.py.
    Verified: 91,686,016 (92M MHA) and 83,821,696 (92M GQA)."""
    d = n_embd
    kv = n_kv_head * head_dim
    emb = 2 * vocab_size * d                      # wte + lm_head (untied)
    attn = d * (n_head * head_dim) + 2 * d * kv + d * d   # q,k,v,o projections
    ffn = 2 * d * ffn_hidden
    norms = (2 * n_layer + 1) * d + n_layer * 2 * head_dim  # pre-norms + final + qk-norm
    return emb + n_layer * (attn + ffn) + norms


def step_seconds(variant, n_params):
    """Conservative per-step seconds: fixed overhead + param-proportional part
    calibrated on the two measured 92M anchors."""
    if variant == "mha":
        return FIXED_STEP_S + (STEP_S_92M_MHA - FIXED_STEP_S) * n_params / PARAMS_92M_MHA
    return FIXED_STEP_S + (STEP_S_84M_GQA - FIXED_STEP_S) * n_params / PARAMS_84M_GQA


def _run_entry(name, config, size, variant, group, params, tokens, optional):
    steps = math.ceil(tokens / TOKENS_PER_STEP)
    return {"name": name, "config": config, "size": size, "variant": variant,
            "group": group, "params": params, "tokens": tokens, "steps": steps,
            "est_min": step_seconds(variant, params) * steps / 60.0,
            "optional": optional}


def build_runs(with_token_axis=False):
    runs = []
    for s in SIZES:
        H = s["n_head"]
        for variant, n_kv in (("mha", H), ("gqa", 1)):
            p = expected_params(s["n_layer"], s["n_embd"], H, n_kv, HEAD_DIM,
                                s["ffn_hidden"], VOCAB)
            runs.append(_run_entry(
                f"{s['name']}_{variant}", f"configs/scale_{s['name']}_{variant}.yaml",
                s["name"], variant, f"{H} kv -> 1", p, s["tokens"], False))
    if with_token_axis:
        s = SIZES[0]
        H = s["n_head"]
        for variant, n_kv in (("mha", H), ("gqa", 1)):
            p = expected_params(s["n_layer"], s["n_embd"], H, n_kv, HEAD_DIM,
                                s["ffn_hidden"], VOCAB)
            runs.append(_run_entry(
                f"{s['name']}_{variant}_half", f"configs/scale_{s['name']}_{variant}.yaml",
                s["name"], variant, f"{H} kv -> 1", p, 500_000_000, True))
    return runs


def do_check(runs):
    """Verify config-vs-formula parameter counts; cross-check with torch meta
    device when torch is importable (always true on the training server)."""
    import yaml
    by_cfg = {}
    for r in runs:
        by_cfg.setdefault(r["config"], r)
    ok = True
    for cfg_path, r in sorted(by_cfg.items()):
        with open(ROOT / cfg_path, "r", encoding="utf-8") as f:
            m = yaml.safe_load(f)["model"]
        p = expected_params(m["n_layer"], m["n_embd"], m["n_head"], m["n_kv_head"],
                            m["head_dim"], m["ffn_hidden"], m["vocab_size"])
        good = (p == r["params"] and m["n_head"] % m["n_kv_head"] == 0
                and m["n_embd"] == m["n_head"] * m["head_dim"]
                and m["head_dim"] == HEAD_DIM and m["vocab_size"] == VOCAB
                and m["sequence_len"] == SEQ_LEN)
        print(f"[check] {cfg_path}: formula={p:,} expected={r['params']:,} "
              f"{'PASS' if good else 'FAIL'}")
        ok = ok and good
    try:
        import torch
        from src.model import GPT, GPTConfig
    except ImportError:
        print("[check] torch unavailable here; formula check only "
              "(run_scaling.sh re-checks on the training server)")
        return ok
    for cfg_path in sorted(by_cfg):
        with open(ROOT / cfg_path, "r", encoding="utf-8") as f:
            m = yaml.safe_load(f)["model"]
        with torch.device("meta"):
            model = GPT(GPTConfig(**m))
        total = sum(q.numel() for q in model.parameters())
        exp = by_cfg[cfg_path]["params"]
        good = total == exp
        print(f"[check] torch meta {cfg_path}: {total:,} expected {exp:,} "
              f"{'PASS' if good else 'FAIL'}")
        ok = ok and good
    return ok


def do_plan(runs):
    print(f"tokens/step = {TOKENS_PER_STEP:,}  (batch {TOTAL_BATCH} x {SEQ_LEN})")
    print(f"{'name':<16}{'config':<32}{'params':>13}{'tokens':>13}"
          f"{'steps':>8}{'est_min':>9}{'cum_min':>9}")
    cum = 0.0
    for r in runs:
        cum += r["est_min"]
        tag = "  (optional)" if r["optional"] else ""
        print(f"{r['name']:<16}{r['config']:<32}{r['params']:>13,}"
              f"{r['tokens']:>13,}{r['steps']:>8}{r['est_min']:>9.1f}"
              f"{cum:>9.1f}{tag}")
    print(f"train total ~{cum / 60:.2f} h; eval ~{EVAL_MIN_PER_MODEL * len(runs) / 60:.2f} h"
          f" -> ~{(cum + EVAL_MIN_PER_MODEL * len(runs)) / 60:.2f} h"
          " (the 92M pair costs nothing: main runs are reused)")


def tee_run(cmd, log_path):
    """Run cmd (cwd=ROOT), streaming stdout to console and log file."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"$ {' '.join(str(c) for c in cmd)}", flush=True)
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1,
                                cwd=str(ROOT),
                                env={**os.environ, "PYTHONUNBUFFERED": "1"})
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
        code = proc.wait()
    return code, time.time() - t0


def discover_tasks(cfg_path):
    """Split tasks.json into the ZhoBLiMP task and the discriminative rest.
    Generation tasks (cmrc2018/drcd) and the unlabeled diagnostics set are
    excluded: at 92M both models score EM=0 and row-by-row greedy decode is
    the slowest part of the suite -- dropping it keeps the 8 h budget."""
    import yaml
    with open(ROOT / cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    eval_dir = (ROOT / cfg["data"]["eval_dir"]).resolve()
    tasks_path = eval_dir / "benchmarks" / "tasks.json"
    zhoblimp, disc = "zhoblimp", ["afqmc", "tnews", "iflytek", "ocnli", "cmnli",
                                  "cluewsc2020", "csl", "chid", "c3"]
    try:
        with open(tasks_path, "r", encoding="utf-8") as f:
            tasks = json.load(f)
        mp, rest = [], []
        for t in tasks:
            if (t.get("kind") == "reading_generation"
                    or "diagnostics" in t.get("name", "")):
                continue
            (mp if t.get("kind") == "minimal_pairs" else rest).append(t["name"])
        if mp:
            zhoblimp = mp[0]
        if rest:
            disc = rest
        print(f"[eval] tasks.json: zhoblimp={zhoblimp}; "
              f"discriminative tasks = {len(disc)} ({', '.join(disc)})")
    except FileNotFoundError:
        print(f"[eval][warn] {tasks_path} not found; using hardcoded task names")
    return zhoblimp, disc


def eval_main(args):
    """Fast re-eval of the reused 92M main runs: BPB (4 sets) + one bench pass
    over ZhoBLiMP + the discriminative tasks. Generation tasks (cmrc2018/drcd)
    are skipped: at 92M both models score EM=0 and row-by-row greedy decode is
    the slowest part of the suite. Writes results/bpb_{baseline,gqa}.json and
    results/bench_{baseline,gqa}.json exactly where build_summary() reads them,
    so the 92M rows of the scaling summary fill in automatically."""
    zhoblimp, disc = discover_tasks("configs/baseline.yaml")
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    for v, cfg in (("baseline", "configs/baseline.yaml"),
                   ("gqa", "configs/gqa.yaml")):
        ckpt = ROOT / "runs" / v / "ckpt.pt"
        if not ckpt.exists():
            print(f"[main] {v}: no ckpt.pt, skip")
            continue
        common = ["--ckpt", str(ckpt), "--config", cfg, "--device", "cuda"]
        if args.dry_run:
            print(f"[dry-run] bpb -> results/bpb_{v}.json")
            print(f"[dry-run] bench --only {zhoblimp} {' '.join(disc)} "
                  f"--batch-rows 16 -> results/bench_{v}.json")
            continue
        code1, dt1 = tee_run([sys.executable, "-m", "src.eval_bpb", *common,
                              "--out", str(res / f"bpb_{v}.json")],
                             res / f"eval_bpb_{v}.log")
        print(f"[main] {v} bpb: {'ok' if code1 == 0 else 'FAILED'} "
              f"({dt1 / 60:.1f} min)")
        code2, dt2 = tee_run(
            [sys.executable, "-m", "src.eval_bench", *common,
             "--only", zhoblimp, *disc, "--batch-rows", "16",
             "--out", str(res / f"bench_{v}.json")],
            res / f"eval_bench_{v}.log")
        print(f"[main] {v} bench: {'ok' if code2 == 0 else 'FAILED'} "
              f"({dt2 / 60:.1f} min)")


def train_done(run):
    return (ROOT / "runs" / "scale" / run["name"] / "TRAIN_DONE").exists()


def train_one(run, args):
    out = ROOT / "runs" / "scale" / run["name"]
    done = out / "TRAIN_DONE"
    ckpt = out / "ckpt.pt"
    if done.exists():
        print(f"[train] {run['name']}: TRAIN_DONE exists, skip")
        return "done"
    cmd = [sys.executable, "-m", "src.train", "--config", run["config"],
           "--out", str(out), "--max-tokens", str(run["tokens"]),
           "--save-every", "5000", "--eval-every", "5000",
           "--curve-every", "4000", "--log-every", "100"]
    if ckpt.exists():
        cmd.append("--resume")
        print(f"[train] {run['name']}: resuming from existing ckpt.pt")
    if args.dry_run:
        print(f"[dry-run] {' '.join(str(c) for c in cmd)}")
        return "dry"
    out.mkdir(parents=True, exist_ok=True)
    code, dt = tee_run(cmd, out / "console.log")
    if code != 0:
        print(f"[train] {run['name']} FAILED after {dt / 60:.1f} min "
              "(see console.log)")
        return "failed"
    done.write_text(json.dumps({"tokens": run["tokens"], "minutes": dt / 60}),
                    encoding="utf-8")
    print(f"[train] {run['name']} OK ({dt / 60:.1f} min)")
    return "ok"


def eval_one(run, args, zhoblimp, disc, elapsed_min):
    ckpt = ROOT / "runs" / "scale" / run["name"] / "ckpt.pt"
    done = ROOT / "results" / "scale" / f"EVAL_DONE_{run['name']}"
    if not ckpt.exists():
        print(f"[eval] {run['name']}: no ckpt.pt, skip")
        return "no-ckpt"
    if done.exists():
        print(f"[eval] {run['name']}: EVAL_DONE exists "
              f"({done.read_text(encoding='utf-8').strip() or 'empty'}), skip "
              "(delete the marker file to force re-eval)")
        return "done"
    res = ROOT / "results" / "scale"
    res.mkdir(parents=True, exist_ok=True)
    common = ["--ckpt", str(ckpt), "--config", run["config"], "--device", "cuda"]
    jobs = [
        ("bpb", [sys.executable, "-m", "src.eval_bpb", *common],
         res / f"bpb_{run['name']}.json", EVAL_MIN_PER_MODEL * 0.4),
        ("zhoblimp", [sys.executable, "-m", "src.eval_bench", *common,
                      "--only", zhoblimp, "--batch-rows", "16"],
         res / f"bench_zhoblimp_{run['name']}.json", EVAL_MIN_PER_MODEL * 0.3),
        ("disc", [sys.executable, "-m", "src.eval_bench", *common,
                  "--only", *disc, "--batch-rows", "16"],
         res / f"bench_disc_{run['name']}.json", EVAL_MIN_PER_MODEL * 0.3),
    ]
    status = []
    for tag, cmd, out_json, est in jobs:
        if (args.budget_hours and not args.no_guard
                and elapsed_min() + est > args.budget_hours * 60):
            print(f"[eval] {run['name']}/{tag}: skipped by budget guard "
                  f"(elapsed {elapsed_min():.0f} min, est {est:.0f} min)")
            status.append(f"{tag}:skipped_budget")
            continue
        if args.dry_run:
            print(f"[dry-run] {' '.join(str(c) for c in cmd)} --out {out_json}")
            status.append(f"{tag}:dry")
            continue
        code, dt = tee_run(cmd + ["--out", str(out_json)],
                           res / f"{tag}_{run['name']}.log")
        status.append(f"{tag}:{'ok' if code == 0 else 'failed'}")
        if code != 0:
            print(f"[eval] {run['name']}/{tag} FAILED after {dt / 60:.1f} min")
    if not args.dry_run:
        (res / f"EVAL_DONE_{run['name']}").write_text(" ".join(status) + "\n",
                                                      encoding="utf-8")
    return status


def _load_json(rel):
    p = ROOT / rel
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _train_hours(name):
    try:
        txt = (ROOT / "runs" / "scale" / name / "TRAIN_DONE").read_text(
            encoding="utf-8")
        return json.loads(txt).get("minutes", 0) / 60
    except (OSError, ValueError):
        return None


def _bench_scores(bench, zhoblimp_name):
    """(zhoblimp_acc, disc_avg, per_task) from an eval_bench output json.
    chid falls back to group_accuracy; generation tasks carry no accuracy key
    and are ignored, so this also works on the single-file 92M bench outputs."""
    if not bench:
        return None, None, {}
    res = bench.get("results", {})
    zho, per, accs = None, {}, []
    for name, r in res.items():
        if name == zhoblimp_name:
            zho = r.get("accuracy")
            continue
        acc = r.get("accuracy", r.get("group_accuracy"))
        if acc is not None:
            per[name] = acc
            accs.append(acc)
    return zho, (sum(accs) / len(accs) if accs else None), per


def _fmt(v, nd=4):
    if v is None:
        return "—"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def _fmt_pp(v):
    return "—" if v is None else f"{100 * v:.2f}%"


def build_summary(args, runs):
    zhoblimp, _ = discover_tasks(runs[0]["config"])
    rows = []
    for variant, bpb_rel, bench_rel, hours in (
            ("mha", "results/bpb_baseline.json", "results/bench_baseline.json",
             "9.0 (main run)"),
            ("gqa", "results/bpb_gqa.json", "results/bench_gqa.json",
             "7.0 (main run)")):
        bpb = _load_json(bpb_rel) or {}
        zho, davg, _ = _bench_scores(_load_json(bench_rel), zhoblimp)
        rows.append({"size_key": "92M", "size": "92M", "variant": variant,
                     "params": PARAMS_92M_MHA if variant == "mha" else PARAMS_84M_GQA,
                     "tokens": 5_000_000_000, "train_hours": hours,
                     "bpb_fw2_dev": bpb.get("fineweb2_dev"),
                     "bpb_mean_dev": bpb.get("mean_dev"),
                     "bpb_mean_test": bpb.get("mean_test"),
                     "zhoblimp": zho, "disc_avg": davg})
    for r in runs:
        half = r["name"].endswith("_half")
        base = {"s1": "S1", "s2": "S2"}[r["size"]]
        bpb = _load_json(Path("results/scale") / f"bpb_{r['name']}.json") or {}
        zho = _bench_scores(_load_json(Path("results/scale")
                              / f"bench_zhoblimp_{r['name']}.json"), zhoblimp)[0]
        _, davg, _ = _bench_scores(_load_json(Path("results/scale")
                                   / f"bench_disc_{r['name']}.json"), zhoblimp)
        th = _train_hours(r["name"])
        rows.append({
            "size_key": base + ("@0.5B" if half else ""),
            "size": base + ("@0.5B" if half else "") + f" ({r['params'] / 1e6:.1f}M)",
            "variant": r["variant"], "params": r["params"], "tokens": r["tokens"],
            "train_hours": f"{th:.2f}" if th else "—",
            "bpb_fw2_dev": bpb.get("fineweb2_dev"),
            "bpb_mean_dev": bpb.get("mean_dev"),
            "bpb_mean_test": bpb.get("mean_test"),
            "zhoblimp": zho, "disc_avg": davg})
    res_dir = ROOT / "results" / "scale"
    res_dir.mkdir(parents=True, exist_ok=True)
    with open(res_dir / "scaling_summary.json", "w", encoding="utf-8") as f:
        json.dump({"generated_by": "scripts/run_scaling.py",
                   "zhoblimp_task": zhoblimp, "rows": rows}, f,
                  ensure_ascii=False, indent=1)
    lines = [
        "# Scaling summary (auto-generated by scripts/run_scaling.py)",
        "",
        "| 规模 | 变体 | 参数量 | tokens | 训练卡时 h | BPB fw2_dev |"
        " BPB mean_dev | BPB mean_test | ZhoBLiMP | 判别式平均 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['size']} | {r['variant']} | {r['params']:,} | {r['tokens']:,} |"
            f" {r['train_hours']} | {_fmt(r['bpb_fw2_dev'])} |"
            f" {_fmt(r['bpb_mean_dev'])} | {_fmt(r['bpb_mean_test'])} |"
            f" {_fmt_pp(r['zhoblimp'])} | {_fmt_pp(r['disc_avg'])} |")
    for size_key in dict.fromkeys(r["size_key"] for r in rows):
        pair = {r["variant"]: r for r in rows if r["size_key"] == size_key}
        if "mha" not in pair or "gqa" not in pair:
            continue
        m, g = pair["mha"], pair["gqa"]
        rel = zho = dsc = "—"
        if m["bpb_mean_dev"] is not None and g["bpb_mean_dev"] is not None:
            rel = f"{100 * (g['bpb_mean_dev'] - m['bpb_mean_dev']) / m['bpb_mean_dev']:+.2f}%"
        if m["zhoblimp"] is not None and g["zhoblimp"] is not None:
            zho = f"{100 * (g['zhoblimp'] - m['zhoblimp']):+.2f}pp"
        if m["disc_avg"] is not None and g["disc_avg"] is not None:
            dsc = f"{100 * (g['disc_avg'] - m['disc_avg']):+.2f}pp"
        def _d(field):
            if m[field] is None or g[field] is None:
                return "—"
            return f"{g[field] - m[field]:+.4f}"
        lines.append(
            f"| {m['size']} | Δ(gqa−mha) | {g['params'] - m['params']:,} | — | — |"
            f" {_d('bpb_fw2_dev')} | {_d('bpb_mean_dev')} ({rel}) |"
            f" {_d('bpb_mean_test')} | {zho} | {dsc} |")
    lines += [
        "",
        "判读：每个规模的 Δ 方向与主实验一致（BPB +、ZhoBLiMP −）即“效果随规模一致”；",
        "Δ 幅度随规模的趋势即“GQA 质量代价的规模效应”。— 表示未完成或被预算守卫跳过；",
        "明细见 results/scale/*.json；92M 行卡时为主实验实测值。",
    ]
    with open(res_dir / "scaling_summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[summary] wrote {res_dir / 'scaling_summary.md'}")


def run_pipeline(runs, args):
    t0 = time.time()

    def elapsed_min():
        return (time.time() - t0) / 60.0

    zhoblimp, disc = discover_tasks(runs[0]["config"])
    budget = args.budget_hours * 60 if args.budget_hours else None
    print(f"[pipeline] phase={args.phase} budget={args.budget_hours} h "
          f"dry_run={args.dry_run} runs={len(runs)}")
    for run in runs:
        already = train_done(run)
        est = 0.0 if already else run["est_min"]
        projected = elapsed_min() + est + EVAL_MIN_PER_MODEL
        if (budget and not args.no_guard and not already
                and args.phase != "eval" and projected > budget):
            print(f"[guard] {run['name']}: projected {projected:.0f} min > budget "
                  f"{budget:.0f} min -> skip run (elapsed {elapsed_min():.0f} min)")
            continue
        if args.phase in ("all", "train"):
            st = train_one(run, args)
            if st == "failed" and not args.keep_going:
                print("[pipeline] aborting after failed training "
                      "(--keep-going to continue)")
                break
        if args.phase in ("all", "eval"):
            eval_one(run, args, zhoblimp, disc, elapsed_min)
    if not args.dry_run:
        build_summary(args, runs)


def main():
    ap = argparse.ArgumentParser(
        description="Scaling experiment driver (see module docstring)")
    ap.add_argument("--plan", action="store_true",
                    help="print the run plan and time estimates, then exit")
    ap.add_argument("--check", action="store_true",
                    help="verify parameter counts (formula + torch meta), then exit")
    ap.add_argument("--phase", default="all", choices=["all", "train", "eval"],
                    help="which part of the pipeline to run")
    ap.add_argument("--budget-hours", type=float, default=8.0,
                    help="wall-clock budget for train+eval (0 disables the guard)")
    ap.add_argument("--no-guard", action="store_true",
                    help="disable the budget guard")
    ap.add_argument("--with-token-axis", action="store_true",
                    help="add the optional S1 @0.5B token pair (+~1.3 h)")
    ap.add_argument("--keep-going", action="store_true",
                    help="continue with remaining runs after a failed training")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the commands without running them")
    ap.add_argument("--summary-only", action="store_true",
                    help="(re)build results/scale/scaling_summary.{json,md} from "
                         "existing result files, then exit (no train/eval)")
    ap.add_argument("--main-eval", action="store_true",
                    help="re-eval the reused 92M runs (fast: BPB + ZhoBLiMP + "
                         "discriminative) and rebuild the summary, then exit")
    args = ap.parse_args()
    runs = build_runs(args.with_token_axis)
    if args.check:
        sys.exit(0 if do_check(runs) else 1)
    if args.plan:
        do_plan(runs)
        return
    if args.summary_only:
        build_summary(args, runs)
        return
    if args.main_eval:
        eval_main(args)
        if not args.dry_run:
            build_summary(args, runs)
        return
    run_pipeline(runs, args)


if __name__ == "__main__":
    main()




