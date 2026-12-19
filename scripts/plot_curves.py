"""Report figures from <run>/metrics.jsonl only (no GPU re-scoring needed).

All three figures read the JSONL logs written by src/train.py: records with a
"loss" key every --log-every steps and records with a "bpb_dev" key every
--eval-every steps (inline fineweb2_dev BPB scored during training).

Figure 1  fig1_train_loss.png    train loss vs steps (log-x); 2 subplots,
                                 left = baseline (MHA), right = gqa.  Raw
                                 curve (thin) + moving average (thick).
Figure 2  fig2_bpb.png           inline dev BPB vs steps, same layout.
                                 Caveat: the 92M main runs recorded these
                                 points with the pre-fix eval_bpb (column
                                 alignment bug, values inflated).  Both
                                 models share the same protocol, so trends
                                 and the relative gap stay valid, but the
                                 absolute values must not be mixed with the
                                 re-scored table values.  Re-scored snapshot
                                 curves (<run>/bpb_curve.json from
                                 scripts/eval_bpb_curve.py) use the fixed
                                 protocol: pass --prefer-curve to swap them
                                 in when present.
Figure 3  fig3_scale_curves.png  every metrics.jsonl under --scale-dir
                                 (default runs/scale/*/), one column per run
                                 (sorted by name): top row = train loss,
                                 bottom row = inline dev BPB.  The scale runs
                                 trained after the eval_bpb fix, so their
                                 inline bpb_dev uses the correct protocol.

Usage:
  python scripts/plot_curves.py                    # all three figures
  python scripts/plot_curves.py --outdir results
  python scripts/plot_curves.py --prefer-curve     # use bpb_curve.json when present
  python scripts/plot_curves.py --linear-loss-x    # linear x for the loss panels
  python scripts/plot_curves.py --no-scale         # skip figure 3

All paths (defaults and --* args alike) are resolved against the repo root
(the script's grandparent directory), matching scripts/run_scaling.py, so
the script works from any cwd -- e.g. `python scripts/plot_curves.py` from
the repo root or `python plot_curves.py` from inside scripts/.
"""
import argparse
import glob
import json
import os

try:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")  # headless-safe (server / no display)
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
except ImportError as e:  # keep argparse usable on machines without deps
    np = plt = FuncFormatter = None
    _import_error = e

COLOR = {"baseline": "#1f77b4", "gqa": "#d62728"}
LABEL = {"baseline": "Baseline (MHA)", "gqa": "GQA"}
SCALE_COLORS = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b")
STEP_TICKS = [100, 200, 300, 500, 1000, 2000, 3000, 5000, 10000,
              20000, 30000, 50000, 80000, 100000, 200000]
CURVE_SETS = ("fineweb2_dev", "wikipedia_dev")


def fmt_step(v):
    return f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"


def read_metrics(run):
    """Parse <run>/metrics.jsonl -> (loss_pts, bpb_pts); points are
    (step, value), sorted by step.  Tolerates a missing file and a truncated
    trailing line; unknown record keys are ignored."""
    path = os.path.join(run, "metrics.jsonl")
    loss_pts, bpb_pts = [], []
    if not os.path.exists(path):
        return loss_pts, bpb_pts
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # tolerate a truncated trailing line
            step = int(rec.get("step", 0))
            if "loss" in rec:
                loss_pts.append((step, float(rec["loss"])))
            elif "bpb_dev" in rec:
                bpb_pts.append((step, float(rec["bpb_dev"])))
    loss_pts.sort()
    bpb_pts.sort()
    return loss_pts, bpb_pts


def read_curve(run, sets=CURVE_SETS):
    """<run>/bpb_curve.json -> {set: [(step, bpb), ...]} or None.  Re-scored
    snapshots under the fixed protocol (scripts/eval_bpb_curve.py)."""
    path = os.path.join(run, "bpb_curve.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    out = {s: [] for s in sets}
    for p in data.get("points", []):
        for s in sets:
            if s in p:
                out[s].append((int(p["step"]), float(p[s])))
    for s in out:
        out[s].sort()
    return out


def moving_average(y, w):
    """Centered moving average; edges held at the nearest valid value."""
    y = np.asarray(y, dtype=float)
    if w <= 1 or len(y) < w:
        return None
    c = np.cumsum(np.insert(y, 0, 0.0))
    sm = (c[w:] - c[:-w]) / w
    out = np.full(len(y), np.nan)
    half = (w - 1) // 2
    out[half:half + len(sm)] = sm
    out[:half] = sm[0]
    out[half + len(sm):] = sm[-1]
    return out


def style_x(ax, xs, log=True):
    if log and len(xs):
        ax.set_xscale("log")
        lo, hi = min(xs), max(xs)
        ticks = [t for t in STEP_TICKS if 0.7 * lo <= t <= 1.3 * hi]
        if len(ticks) >= 2:
            ax.set_xticks(ticks)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_step(v)))
    ax.grid(True, which="major", alpha=0.3)
    ax.set_xlabel("Training steps")


def draw_loss(ax, run, loss_pts, color, label, smooth, linear):
    xs = [s for s, _ in loss_pts]
    if loss_pts:
        ys = [v for _, v in loss_pts]
        ax.plot(xs, ys, lw=0.7, alpha=0.3, color=color, label="raw (per log)")
        sm = moving_average(ys, smooth)
        if sm is not None:
            ax.plot(xs, sm, lw=1.8, color=color,
                    label=f"moving avg (w={smooth})")
        ax.legend(loc="upper right", framealpha=0.9)
    else:
        ax.text(0.5, 0.5, f"no metrics.jsonl in {run}",
                ha="center", va="center", transform=ax.transAxes)
    style_x(ax, xs, log=not linear)
    ax.set_title(label)
    ax.set_ylabel("Train loss")


def draw_bpb(ax, run, bpb_pts, curve, color, label, legend=True):
    """One BPB subplot.  Default source: inline bpb_dev records from
    metrics.jsonl; when curve is given (--prefer-curve), the re-scored
    bpb_curve.json points replace them (one line per eval set)."""
    xs = []
    if curve is not None:
        for i, s in enumerate(CURVE_SETS):
            pts = curve.get(s) or []
            if pts:
                xs = [p[0] for p in pts]
                ax.plot(xs, [p[1] for p in pts], lw=1.6, marker="o", ms=4,
                        color=color, ls="-" if i == 0 else "--",
                        label=f"re-scored {s}")
    elif bpb_pts:
        xs = [s for s, _ in bpb_pts]
        ax.plot(xs, [v for _, v in bpb_pts], lw=1.6, marker="o", ms=4,
                color=color, label="bpb_dev (inline)")
    if xs and legend:
        ax.legend(loc="upper right", framealpha=0.9)
    elif not xs:
        ax.text(0.5, 0.5, f"no bpb records in {run}",
                ha="center", va="center", transform=ax.transAxes)
    style_x(ax, xs)
    ax.set_title(label)
    ax.set_ylabel("Dev BPB (fineweb2_dev)")


def find_scale_runs(scale_dir):
    """Every directory under scale_dir that contains a metrics.jsonl."""
    return sorted(os.path.dirname(p) for p in
                  glob.glob(os.path.join(scale_dir, "*", "metrics.jsonl")))


def save(fig, outdir, fname):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, fname)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"saved {os.path.abspath(path)}")
    return path


def main():
    ap = argparse.ArgumentParser(
        description="Report figures from runs/*/metrics.jsonl "
                    "(see module docstring).")
    ap.add_argument("--baseline-run", default="runs/baseline")
    ap.add_argument("--gqa-run", default="runs/gqa")
    ap.add_argument("--scale-dir", default="runs/scale")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--smooth", type=int, default=25,
                    help="moving-average window (in log entries) for loss")
    ap.add_argument("--linear-loss-x", action="store_true",
                    help="linear x axis for the loss panels instead of log")
    ap.add_argument("--prefer-curve", action="store_true",
                    help="figure 2: use re-scored <run>/bpb_curve.json "
                         "instead of inline bpb_dev records when present")
    ap.add_argument("--no-scale", action="store_true",
                    help="skip figure 3 (scale runs)")
    args = ap.parse_args()

    if plt is None:
        raise SystemExit(f"matplotlib/numpy are required: "
                         f"pip install matplotlib numpy ({_import_error})")

    # Resolve every path against the repo root (the script's grandparent
    # dir), mirroring scripts/run_scaling.py -- the script then works from
    # any cwd (repo root, scripts/, or elsewhere).
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def resolve(p):
        return p if os.path.isabs(p) \
            else os.path.normpath(os.path.join(root, p))

    args.baseline_run = resolve(args.baseline_run)
    args.gqa_run = resolve(args.gqa_run)
    args.scale_dir = resolve(args.scale_dir)
    args.outdir = resolve(args.outdir)

    runs = [("baseline", args.baseline_run), ("gqa", args.gqa_run)]
    metrics = {name: read_metrics(run) for name, run in runs}
    curves = {name: read_curve(run) for name, run in runs} \
        if args.prefer_curve else {name: None for name, _ in runs}
    for name, run in runs:
        if args.prefer_curve and curves[name] is None:
            print(f"[warn] --prefer-curve: {run}/bpb_curve.json not found; "
                  "falling back to inline bpb_dev records")
        if not metrics[name][0] and not metrics[name][1]:
            print(f"[warn] {name}: no metrics.jsonl records under {run} "
                  "-> its panels will be empty")

    # ---- Figure 1: train loss vs steps (baseline | gqa) ------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, (name, run) in zip(axes, runs):
        draw_loss(ax, run, metrics[name][0], COLOR[name], LABEL[name],
                  args.smooth, args.linear_loss_x)
    fig.suptitle("Train loss vs training steps")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, args.outdir, "fig1_train_loss.png")

    # ---- Figure 2: dev BPB vs steps (baseline | gqa) ---------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, (name, run) in zip(axes, runs):
        draw_bpb(ax, run, metrics[name][1], curves[name], COLOR[name],
                 LABEL[name])
    fig.suptitle("Dev BPB vs training steps"
                 + (" (re-scored snapshots)" if args.prefer_curve
                    else " (inline bpb_dev)"))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, args.outdir, "fig2_bpb.png")

    # ---- Figure 3: scale runs, one column each (loss top / bpb bottom) ---
    if not args.no_scale:
        scale_runs = find_scale_runs(args.scale_dir)
        if scale_runs:
            print(f"[fig3] {len(scale_runs)} scale run(s) under "
                  f"{args.scale_dir}: "
                  + ", ".join(os.path.basename(os.path.normpath(r))
                              for r in scale_runs))
            n = len(scale_runs)
            fig, axes = plt.subplots(2, n, figsize=(3.4 * n, 7.6),
                                     squeeze=False)
            for j, run in enumerate(scale_runs):
                color = SCALE_COLORS[j % len(SCALE_COLORS)]
                name = os.path.basename(os.path.normpath(run))
                loss_pts, bpb_pts = read_metrics(run)
                draw_loss(axes[0][j], run, loss_pts, color, name,
                          args.smooth, args.linear_loss_x)
                draw_bpb(axes[1][j], run, bpb_pts, None, color, name,
                         legend=(j == 0))
            fig.suptitle(f"Scale runs ({args.scale_dir}): "
                         "train loss / inline dev BPB")
            fig.tight_layout(rect=(0, 0, 1, 0.95))
            save(fig, args.outdir, "fig3_scale_curves.png")
        else:
            print(f"[warn] no metrics.jsonl under {args.scale_dir}; "
                  "figure 3 skipped")

    for name, run in runs:
        l_pts, b_pts = metrics[name]
        src = ("re-scored bpb_curve.json" if curves[name]
               else "inline bpb_dev")
        print(f"[{name}] loss_pts={len(l_pts)} bpb_pts={len(b_pts)} "
              f"(fig2 source: {src})")


if __name__ == "__main__":
    main()
