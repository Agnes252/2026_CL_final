"""Train the SentencePiece unigram tokenizer required by the assignment.

Settings follow zh-baseline-5b-data/tokenizer/settings.json:
  - SentencePiece unigram, vocab_size=24000, character_coverage=0.9995
  - byte_fallback=True, special ids: unk=0 bos=1 eos=2 pad=3
  - normalizer nmt_nfkc (add_dummy_prefix / remove_extra_whitespaces /
    escape_whitespaces all on), one text fragment per LF line, UTF-8
  - max_sentence_length=16384, shuffle_input_sentence=False

Usage:
  python tokenizer/train_tokenizer.py \
      --input ../zh-baseline-5b-data/tokenizer/train.txt \
      --model-prefix tokenizer/zh_sp_24k
  (CPU only, ~10-30 min for the 33.5 MB train.txt)
"""
import argparse
import json
import os

import sentencepiece as spm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="../zh-baseline-5b-data/tokenizer/train.txt")
    ap.add_argument("--settings", default=None,
                    help="settings.json to read params from (default: alongside --input)")
    ap.add_argument("--model-prefix", default="tokenizer/zh_sp_24k")
    ap.add_argument("--vocab-size", type=int, default=24000)
    args = ap.parse_args()

    settings_path = args.settings or os.path.join(
        os.path.dirname(os.path.abspath(args.input)), "settings.json")
    spec = {}
    if os.path.exists(settings_path):
        with open(settings_path, encoding="utf-8") as f:
            spec = json.load(f)
        print(f"loaded settings: {settings_path}")

    vocab_size = spec.get("vocab_size", args.vocab_size)
    norm = spec.get("normalizer", {})
    spm.SentencePieceTrainer.Train(
        input=args.input,
        model_prefix=args.model_prefix,
        model_type="unigram",
        vocab_size=vocab_size,
        character_coverage=spec.get("character_coverage", 0.9995),
        byte_fallback=spec.get("byte_fallback", True),
        unk_id=spec.get("special_ids", {}).get("unk", 0),
        bos_id=spec.get("special_ids", {}).get("bos", 1),
        eos_id=spec.get("special_ids", {}).get("eos", 2),
        pad_id=spec.get("special_ids", {}).get("pad", 3),
        normalization_rule_name=norm.get("name", "nmt_nfkc"),
        add_dummy_prefix=norm.get("add_dummy_prefix", True),
        remove_extra_whitespaces=norm.get("remove_extra_whitespaces", True),
        escape_whitespaces=norm.get("escape_whitespaces", True),
        max_sentence_length=spec.get("max_sentence_length", 16384),
        shuffle_input_sentence=spec.get("shuffle_input_sentence", False),
        input_sentence_size=0,          # use the full training text
        num_threads=spec.get("num_threads", 16),
    )
    print(f"saved {args.model_prefix}.model / {args.model_prefix}.vocab "
          f"(vocab_size={vocab_size})")


if __name__ == "__main__":
    main()
