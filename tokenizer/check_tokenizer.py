"""Compare the self-trained tokenizer against the course-frozen one.

Checks (PLAN P1 acceptance):
  - vocab size and special token ids
  - piece-set overlap between the two models
  - round-trip encode/decode correctness on both models
  - token-sequence agreement on Chinese probes (incl. byte-fallback stress)
    and on a sample of real train.txt lines

Usage (from zh-llm-cl/):
  python tokenizer/check_tokenizer.py
"""
import argparse
import json
import os
import random

import sentencepiece as spm

PROBES = [
    "中国的首都是北京。",
    "人工智能技术的最新进展包括大语言模型与多模态系统。",
    "Hello world! 123 456",                       # latin + digits
    "温度是25°C，湿度68%。",                       # symbols
    "𠮷野家的菜单里有丼饭。",                       # rare CJK (byte fallback)
    "emoji test 🙂🚀🎉",                            # emoji (byte fallback)
    "　全角空格与\t制表符\n换行。",                  # whitespace handling
]


def load(path):
    sp = spm.SentencePieceProcessor()
    sp.Load(path)
    return sp


def piece_set(sp):
    return {sp.IdToPiece(i) for i in range(sp.GetPieceSize())}


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", default="../zh-baseline-5b-data/tokenizer/tokenizer.model")
    ap.add_argument("--ours", default=os.path.join(here, "zh_sp_24k.model"))
    ap.add_argument("--train-text", default="../zh-baseline-5b-data/tokenizer/train.txt")
    ap.add_argument("--n-lines", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    sp_a, sp_b = load(args.frozen), load(args.ours)   # a=frozen, b=ours
    report = {"frozen": {"path": args.frozen, "vocab_size": sp_a.GetPieceSize()},
              "ours": {"path": args.ours, "vocab_size": sp_b.GetPieceSize()}}

    # special ids
    for name, sp in (("frozen", sp_a), ("ours", sp_b)):
        report[name]["special"] = {"unk": sp.unk_id(), "bos": sp.bos_id(),
                                   "eos": sp.eos_id(), "pad": sp.pad_id()}
    report["special_ids_match"] = (report["frozen"]["special"]
                                   == report["ours"]["special"])

    # piece overlap
    pa, pb = piece_set(sp_a), piece_set(sp_b)
    report["pieces_frozen"] = len(pa)
    report["pieces_ours"] = len(pb)
    report["pieces_intersection"] = len(pa & pb)
    report["pieces_jaccard"] = round(len(pa & pb) / len(pa | pb), 4)

    # round-trip + agreement on probes
    # nmt_nfkc normalizes full-width chars / extra whitespaces by design, so the
    # round-trip target is sp.Normalize(text) (identical for both tokenizers).
    def roundtrip_ok(sp, line):
        # Decode(Encode(x)) must reproduce the normalized text: Normalize()
        # applies nmt_nfkc (full->half width, whitespace folding) and marks
        # word boundaries with '▁'; Decode() maps '▁' back to ' ' and strips
        # the leading dummy prefix.
        target = sp.Normalize(line).replace("▁", " ").strip()
        return sp.Decode(sp.Encode(line)) == target

    n_rt = n_same = 0
    for line in PROBES:
        ids_a = sp_a.Encode(line)
        ids_b = sp_b.Encode(line)
        n_rt += int(roundtrip_ok(sp_a, line) and roundtrip_ok(sp_b, line))
        n_same += int(ids_a == ids_b)
    report["probe_roundtrip_ok"] = n_rt
    report["probe_num"] = len(PROBES)
    report["probe_token_seqs_identical"] = n_same

    # agreement on real training lines
    rng = random.Random(args.seed)
    lines = []
    with open(args.train_text, encoding="utf-8", errors="replace") as f:
        all_lines = f.readlines()
    for line in rng.sample(all_lines, min(args.n_lines, len(all_lines))):
        line = line.rstrip("\n")
        if not line:
            continue
        lines.append(line)
    n_rt_train = 0
    n_same_train = 0
    for line in lines:
        ids_a = sp_a.Encode(line)
        ids_b = sp_b.Encode(line)
        n_rt_train += int(roundtrip_ok(sp_a, line) and roundtrip_ok(sp_b, line))
        n_same_train += int(ids_a == ids_b)
    report["train_line_roundtrip_ok"] = n_rt_train
    report["train_line_num"] = len(lines)
    report["train_line_token_seqs_identical"] = n_same_train

    ok = (report["special_ids_match"]
          and report["probe_roundtrip_ok"] == len(PROBES)
          and report["train_line_roundtrip_ok"] == len(lines)
          and sp_b.GetPieceSize() == 24000)
    report["verdict"] = ("OK - self-trained tokenizer is a valid drop-in "
                         "(differences vs frozen are recorded above)"
                         if ok else "CHECK FAILED")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    out = os.path.join(here, "check_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"report written to {out}")


if __name__ == "__main__":
    main()
