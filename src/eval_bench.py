"""22-task benchmark harness following eval/benchmarks/protocol.json.

Scoring rules implemented (from protocol.json):
  - classification: unnormalized candidate suffix log likelihood from the exact
    shared token prefix, no EOS; prompts tail-truncated to fit 1024 tokens.
  - minimal_pairs (zhoblimp): SLLN-LP alpha=0.5 -- whole-sentence log likelihood
    divided by sqrt(scored token count), no EOS, ties fail.
  - filled_sentence (fewclue/chid): replace the slot with each candidate, other
    slots become 成语; shared-prefix likelihood ratio (== suffix LL from prefix).
  - filled_sentence_assignment (clue/chid): per group, maximum sum log likelihood
    matching without reusing a candidate (exact DP over candidate bitmask).
  - reading_choices (c3): reading prompt template, candidate suffix LL.
  - reading_generation (cmrc2018/drcd): greedy, max 48 new tokens, stop EOS;
    EM and character-level F1 against the answer set (F1 = max over golds).
  - All likelihood scoring runs in sub-batches of 32 sequences to bound fp32
    logit memory; chunking does not alter scores (right-padded rows are
    independent of batch composition).
Context length 1024; FP32, TF32 disabled.

Usage:
  python -m src.eval_bench --ckpt runs/baseline/ckpt.pt --out results/baseline.json
  python -m src.eval_bench --ckpt ... --only zhoblimp --limit 32   # smoke
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.common import (BOS_ID, EOS_ID, PAD_ID, Tokenizer, load_checkpoint,  # noqa: E402
                        load_config, set_eval_precision)

MAX_LEN = 1024
GEN_RESERVE = 48
READING_TEMPLATE = "文章：{context}\n问题：{question}\n答案："


def encode(tokenizer, text):
    return tokenizer.encode(text, add_bos=False, add_eos=False)


MAX_SEQS_PER_FORWARD = 32  # bound fp32 logit memory per forward


def suffix_loglik_batch(model, device, seqs, progress=False):
    """seqs: list of (prefix_len, full_ids). Returns suffix LL (floats), fp32.

    The suffix tokens are full_ids[prefix_len:]; conditioned on everything
    before them (exact shared prefix). Rows are right-padded and processed in
    sub-batches of MAX_SEQS_PER_FORWARD: a 119-choice classification batch or
    the whole ZhoBLiMP suite (35,400 x 2 sentences) would otherwise allocate
    tens of GB of fp32 logits in one forward. Chunking does not change any
    score -- real tokens never attend to trailing PAD columns, so each row's
    log-likelihood is independent of batch composition."""
    out = []
    n_chunks = (len(seqs) + MAX_SEQS_PER_FORWARD - 1) // MAX_SEQS_PER_FORWARD
    for ci in range(n_chunks):
        sub = seqs[ci * MAX_SEQS_PER_FORWARD:(ci + 1) * MAX_SEQS_PER_FORWARD]
        L = max(len(s) for _, s in sub)
        x = torch.full((len(sub), L - 1), PAD_ID, dtype=torch.long)
        t = torch.full((len(sub), L - 1), -100, dtype=torch.long)
        for i, (pl, full) in enumerate(sub):
            n = len(full)
            x[i, :n - 1] = torch.tensor(full[:-1], dtype=torch.long)
            t[i, pl - 1:n - 1] = torch.tensor(full[pl:], dtype=torch.long)
        x, t = x.to(device), t.to(device)
        logits, _ = model(x)  # fp32 by construction
        logprobs = F.log_softmax(logits, dim=-1)
        tgt = t.clamp_min(0).unsqueeze(-1)
        gathered = logprobs.gather(2, tgt).squeeze(-1)
        out.extend((gathered * (t != -100)).sum(dim=1).tolist())
        if progress and (ci % 64 == 0 or ci == n_chunks - 1):
            print(f"  [sll] chunk {ci + 1}/{n_chunks}", flush=True)
    return out


def truncate_prompt(prompt_ids, cont_len):
    """Classifiers retain the last prompt tokens so prompt+cont fits 1024."""
    budget = MAX_LEN - cont_len
    if len(prompt_ids) <= budget:
        return prompt_ids
    return [BOS_ID] + prompt_ids[-(budget - 1):]


def score_candidates(model, tokenizer, device, rows, batch_rows=8):
    """rows: list of dicts with prompt + choices. Returns per row
    (pred_idx, [score per choice]); empty candidate -> -inf."""
    t0 = time.time()
    out = []
    for i in range(0, len(rows), batch_rows):
        chunk = rows[i:i + batch_rows]
        seqs, plan = [], []  # plan[j] = index into seqs per choice (None if empty)
        for r in chunk:
            p_ids = [BOS_ID] + encode(tokenizer, r["prompt"])
            c_lists = [encode(tokenizer, c) for c in r["choices"]]
            max_c = max(1, max(len(c) for c in c_lists))
            p_ids = truncate_prompt(p_ids, max_c)
            per_choice = []
            for c_ids in c_lists:
                if c_ids:
                    seqs.append((len(p_ids), p_ids + c_ids))
                    per_choice.append(len(seqs) - 1)
                else:
                    per_choice.append(None)
            plan.append(per_choice)
        scores = suffix_loglik_batch(model, device, seqs)
        if (i // batch_rows) % 125 == 0:
            done = min(i + batch_rows, len(rows))
            print(f"  [cls] {done}/{len(rows)} rows "
                  f"({done / max(time.time() - t0, 1e-9):.1f} rows/s)", flush=True)
        for per_choice in plan:
            row_scores = [-math.inf if si is None else scores[si]
                          for si in per_choice]
            best = max(range(len(row_scores)), key=lambda j: row_scores[j])
            out.append((best, row_scores))
    return out


def eval_classification(model, tokenizer, device, task, limit):
    rows = task["rows"][:limit] if limit else task["rows"]
    labeled = [r for r in rows if r.get("answer") is not None]
    print(f"[{task['name']}] {len(labeled)} labeled rows x "
          f"{len(task['choices'])} choices", flush=True)
    scored = score_candidates(model, tokenizer, device,
                              [{"prompt": r["prompt"], "choices": task["choices"]}
                               for r in labeled])
    n_ok = sum(1 for (pred, _), r in zip(scored, labeled)
               if pred == int(r["answer"]))
    n = len(labeled)
    res = {"n_scored": n, "accuracy": n_ok / n if n else None}
    return res, [(r["id"], pred) for (pred, _), r in zip(scored, labeled)]


def sentence_norm_loglik(model, tokenizer, device, sentences, alpha=0.5,
                         progress=False):
    """SLLN-LP: whole-sentence log likelihood (BOS-conditioned, no EOS)
    divided by n^alpha with alpha=0.5 (sqrt(scored token count))."""
    seqs, lens = [], []
    for s in sentences:
        ids = encode(tokenizer, s)
        if len(ids) > MAX_LEN - 1:
            ids = ids[:MAX_LEN - 1]
        seqs.append((1, [BOS_ID] + ids))
        lens.append(len(ids))
    lls = suffix_loglik_batch(model, device, seqs, progress=progress)
    return [ll / (n ** alpha) if n else 0.0 for ll, n in zip(lls, lens)]


def eval_minimal_pairs(model, tokenizer, device, task, limit):
    """SLLN-LP pairs: overall accuracy plus per-phenomenon breakdown."""
    rows = task["rows"][:limit] if limit else task["rows"]
    alpha = task.get("alpha", 0.5)
    print(f"[{task['name']}] scoring good sentences...", flush=True)
    goods = sentence_norm_loglik(model, tokenizer, device,
                                 [r["good"] for r in rows], alpha, progress=True)
    print(f"[{task['name']}] scoring bad sentences...", flush=True)
    bads = sentence_norm_loglik(model, tokenizer, device,
                                [r["bad"] for r in rows], alpha, progress=True)
    pairs = list(zip(goods, bads))
    n_ok = sum(1 for g, b in pairs if g > b)  # ties fail per protocol
    by_phen = {}
    for (g, b), r in zip(pairs, rows):
        key = r.get("phenomenon", "unknown")
        ok, n = by_phen.get(key, (0, 0))
        by_phen[key] = (ok + int(g > b), n + 1)
    res = {"n_scored": len(rows), "accuracy": n_ok / len(rows),
           "by_phenomenon": {k: {"accuracy": ok / n, "n": n}
                             for k, (ok, n) in sorted(by_phen.items())}}
    return res, [(r["id"], int(g > b)) for (g, b), r in zip(pairs, rows)]


def strip_slots(text):
    """Any idiom slot marker in the text becomes 成语 (protocol rule)."""
    import re
    return re.sub(r"#idiom\d*#", "成语", text)


def slot_prefix(text, slot):
    """Text before the first occurrence of slot; other slots already 成语."""
    idx = text.find(slot)
    before = text[:idx] if idx >= 0 else text
    return strip_slots(before)


def eval_filled_sentence(model, tokenizer, device, task, limit, batch_rows=8):
    """fewclue/chid: shared-prefix likelihood ratio per candidate."""
    rows = task["rows"][:limit] if limit else task["rows"]
    print(f"[{task['name']}] {len(rows)} rows", flush=True)
    pred_rows = [{"prompt": slot_prefix(r["text"], r["slot"]),
                  "choices": r["choices"]} for r in rows]
    scored = score_candidates(model, tokenizer, device, pred_rows, batch_rows)
    n_ok = sum(1 for (pred, _), r in zip(scored, rows)
               if pred == int(r["answer"]))
    return {"n_scored": len(rows), "accuracy": n_ok / len(rows)}, \
        [(r["id"], pred) for (pred, _), r in zip(scored, rows)]


def assign_no_reuse(scores):
    """Exact max-sum matching (slot -> distinct candidate) via DP over the
    candidate bitmask; greedy fallback when too large."""
    ns, nc = len(scores), max(len(s) for s in scores)
    if nc > 15 or ns > nc:
        return _greedy_assign(scores)
    NEG = -math.inf
    order = [{0: (0.0, None)}]  # mask -> (best_sum, (prev_mask, choice))
    for s in range(ns):
        ndp = {}
        for mask, (val, _) in order[-1].items():
            for c in range(nc):
                if mask >> c & 1:
                    continue
                nm = mask | (1 << c)
                v = val + scores[s][c]
                if ndp.get(nm, (NEG, None))[0] < v:
                    ndp[nm] = (v, (mask, c))
        order.append(ndp)
    mask = max(order[-1], key=lambda m: order[-1][m][0])
    assign = [None] * ns
    for s in range(ns, 0, -1):
        _, (pm, c) = order[s][mask]
        assign[s - 1] = c
        mask = pm
    return assign


def _greedy_assign(scores):
    ns = len(scores)
    cand = sorted(((scores[s][c], s, c) for s in range(ns)
                   for c in range(len(scores[s]))), reverse=True)
    used_s, used_c = set(), set()
    assign = [None] * ns
    for v, s, c in cand:
        if s not in used_s and c not in used_c:
            assign[s] = c
            used_s.add(s)
            used_c.add(c)
    return assign


def eval_chid_assignment(model, tokenizer, device, task, limit, batch_rows=8):
    """clue/chid: per group, max sum log likelihood without candidate reuse."""
    from collections import defaultdict
    rows = task["rows"][:limit] if limit else task["rows"]
    groups = defaultdict(list)
    for r in rows:
        groups[r["group_id"]].append(r)
    print(f"[{task['name']}] {len(groups)} groups / {len(rows)} slots", flush=True)
    flat, group_of = [], []
    for gid, grows in groups.items():
        for r in grows:
            flat.append({"prompt": slot_prefix(r["text"], r["slot"]),
                         "choices": r["choices"]})
            group_of.append(gid)
    scored = score_candidates(model, tokenizer, device, flat, batch_rows)
    mats, answers = defaultdict(list), defaultdict(list)
    for (pred, row_scores), gid in zip(scored, group_of):
        mats[gid].append(row_scores)
    gi = 0
    for gid, grows in groups.items():
        for r in grows:
            answers[gid].append(int(r["answer"]))
            gi += 1
    n_ok, per_group = 0, []
    for gid, mat in mats.items():
        assign = assign_no_reuse(mat)
        ok = all(assign[s] == answers[gid][s] for s in range(len(mat)))
        n_ok += ok
        per_group.append((gid, ok, assign))
    return {"n_groups": len(mats), "n_slots": len(rows),
            "group_accuracy": n_ok / len(mats)}, per_group


def reading_prompt(tokenizer, context, question, reserve):
    """文章：{ctx}\n问题：{q}\n答案： keeping the context HEAD, full question,
    and `reserve` tokens for generation (protocol truncation rule)."""
    tail = encode(tokenizer, "\n问题：" + question + "\n答案：")
    head = encode(tokenizer, "文章：")
    budget = MAX_LEN - len(tail) - len(head) - reserve
    ctx = encode(tokenizer, context)[:max(budget, 1)]
    return head + ctx + tail


def _score_candidates_ids(model, tokenizer, device, rows, batch_rows=8):
    """Like score_candidates but prompts arrive pre-tokenized."""
    t0 = time.time()
    out = []
    for i in range(0, len(rows), batch_rows):
        chunk = rows[i:i + batch_rows]
        seqs, plan = [], []
        for r in chunk:
            c_lists = [encode(tokenizer, c) for c in r["choices"]]
            max_c = max(1, max(len(c) for c in c_lists))
            p_ids = truncate_prompt(r["prompt_ids"], max_c)
            per_choice = []
            for c_ids in c_lists:
                if c_ids:
                    seqs.append((len(p_ids), p_ids + c_ids))
                    per_choice.append(len(seqs) - 1)
                else:
                    per_choice.append(None)
            plan.append(per_choice)
        scores = suffix_loglik_batch(model, device, seqs)
        if (i // batch_rows) % 125 == 0:
            done = min(i + batch_rows, len(rows))
            print(f"  [cls] {done}/{len(rows)} rows "
                  f"({done / max(time.time() - t0, 1e-9):.1f} rows/s)", flush=True)
        for per_choice in plan:
            row_scores = [-math.inf if si is None else scores[si]
                          for si in per_choice]
            best = max(range(len(row_scores)), key=lambda j: row_scores[j])
            out.append((best, row_scores))
    return out


def eval_reading_choices(model, tokenizer, device, task, limit, batch_rows=8):
    """clue/c3: candidate suffix LL from the reading prompt."""
    rows = task["rows"][:limit] if limit else task["rows"]
    print(f"[{task['name']}] {len(rows)} rows", flush=True)
    pred_rows = [{"prompt_ids": reading_prompt(tokenizer, r["context"],
                                               r["question"], 0),
                  "choices": r["choices"]} for r in rows]
    scored = _score_candidates_ids(model, tokenizer, device, pred_rows, batch_rows)
    n_ok = sum(1 for (pred, _), r in zip(scored, rows)
               if pred == int(r["answer"]))
    return {"n_scored": len(rows), "accuracy": n_ok / len(rows)}, \
        [(r["id"], pred) for (pred, _), r in zip(scored, rows)]


def char_f1(pred, gold):
    """Character-level overlap F1 (SQuAD-style; for Chinese, characters are
    the tokens). Whitespace is ignored."""
    import re
    from collections import Counter
    pred = re.sub(r"\s+", "", pred)
    gold = re.sub(r"\s+", "", gold)
    if not pred or not gold:
        return 0.0
    common = sum((Counter(pred) & Counter(gold)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred)
    recall = common / len(gold)
    return 2 * precision * recall / (precision + recall)


def eval_reading_generation(model, tokenizer, device, task, limit):
    """cmrc2018/drcd: greedy, max 48 new tokens, stop EOS; EM and char-F1
    against the answer set (F1 takes the max over the gold answers)."""
    rows = task["rows"][:limit] if limit else task["rows"]
    n_ok, f1_sum, preds = 0, 0.0, []
    t0 = time.time()
    print(f"[{task['name']}] {len(rows)} rows, greedy x{GEN_RESERVE} "
          f"new tokens each (sequential)", flush=True)
    for ri, r in enumerate(rows):
        p_ids = reading_prompt(tokenizer, r["context"], r["question"], GEN_RESERVE)
        x = torch.tensor([p_ids], dtype=torch.long, device=device)
        out = model.generate(x, max_new_tokens=GEN_RESERVE, temperature=0.0,
                             eos_id=EOS_ID)
        pred_ids = out[0, len(p_ids):].tolist()
        if EOS_ID in pred_ids:
            pred_ids = pred_ids[:pred_ids.index(EOS_ID)]
        text = tokenizer.decode(pred_ids, strip_bos=False)
        answers = r.get("answers") or []
        em = any(text.strip() == a.strip() for a in answers)
        f1 = max((char_f1(text, a) for a in answers), default=0.0)
        n_ok += em
        f1_sum += f1
        preds.append((r["id"], text, int(em), round(f1, 4)))
        if (ri + 1) % 50 == 0 or ri + 1 == len(rows):
            print(f"  [gen] {ri + 1}/{len(rows)} rows "
                  f"({(ri + 1) / max(time.time() - t0, 1e-9):.2f} rows/s)",
                  flush=True)
    return {"n_scored": len(rows), "em": n_ok / len(rows),
            "f1": f1_sum / len(rows)}, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--config", default=None, help="config yaml (if no ckpt)")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--tasks", default=None, help="tasks.json path override")
    ap.add_argument("--only", nargs="*", default=None, help="task name filter")
    ap.add_argument("--limit", type=int, default=None, help="rows per task (smoke)")
    ap.add_argument("--batch-rows", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="results json path")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def resolve(p):
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(root, p))

    set_eval_precision()
    if args.ckpt:
        model, ck = load_checkpoint(args.ckpt, device=args.device)
        cfg = load_config(args.config or os.path.join(root, "configs", "baseline.yaml"))
    else:
        assert args.config, "need --ckpt or --config"
        cfg = load_config(args.config)
        from src.common import model_from_yaml
        model = model_from_yaml(args.config).to(args.device)
    eval_dir = resolve(cfg["data"]["eval_dir"])
    tok_path = args.tokenizer or os.path.join(
        os.path.dirname(eval_dir), "tokenizer", "tokenizer.model")
    tokenizer = Tokenizer(tok_path)
    tasks_path = args.tasks or os.path.join(eval_dir, "benchmarks", "tasks.json")
    tasks = json.load(open(tasks_path, encoding="utf-8"))
    if args.only:
        tasks = [t for t in tasks if t["name"] in args.only]

    dispatch = {
        "minimal_pairs": eval_minimal_pairs,
        "classification": eval_classification,
        "filled_sentence": eval_filled_sentence,
        "filled_sentence_assignment": eval_chid_assignment,
        "reading_choices": eval_reading_choices,
        "reading_generation": eval_reading_generation,
    }
    results, predictions = {}, {}
    for t in tasks:
        name, kind = t["name"], t["kind"]
        fn = dispatch.get(kind)
        if fn is None:
            print(f"SKIP unknown kind={kind} for {name}")
            continue
        res, preds = fn(model, tokenizer, args.device, t, args.limit)
        results[name] = {"kind": kind, **res}
        predictions[name] = preds
        print(json.dumps(
            {"task": name,
             **{k: (round(v, 6) if isinstance(v, float) else v)
                for k, v in res.items()}},
            ensure_ascii=False), flush=True)

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"results": results, "predictions": predictions}, f,
                      ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()


