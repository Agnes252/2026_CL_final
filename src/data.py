"""Pretrain data pipeline for train5b.bin (10 GB, little-endian uint16 memmap).

Token layout (from pretrain/manifest.json):
  - sequence s (0-based) occupies global token positions [s*1024, (s+1)*1024)
  - cross-document attention allowed: no doc masking inside a sequence
  - next-token pairs: target[j] = tokens[s*1024+j]; input[j] = tokens[s*1024+j-1]
  - only global position 0 (sequence 0, j=0) uses BOS=1 as input
  - targets past EOF (global token 5,000,000,000) are -100 (ignore_index)
  - input indices clamp to the last available token
  - training consumes sequences in the fixed order given by global_order5b.npy

IMPORTANT (NumPy 2.x NEP-50 pitfall): token gathers are cast to int64 BEFORE
np.where. Under NumPy >= 2.0, np.where(valid, uint16_tokens, -100) promotes to
uint16 and silently wraps -100 into 65436 for the invalid tail of the final
sequence -> CUDA cross-entropy device-side assert. Casting first is
version-proof (NumPy 1.x legacy promotion happened to mask this). A defensive
OOV guard (token >= vocab_size) is kept as a safety net.
"""
import numpy as np
import torch

BOS_ID = 1
IGNORE_INDEX = -100


class PretrainData:
    def __init__(self, bin_path, order_path, seq_len=1024,
                 total_tokens=None, bos_id=BOS_ID, ignore_index=IGNORE_INDEX,
                 vocab_size=24000, unk_id=0):
        self.tokens = np.memmap(bin_path, dtype="<u2", mode="r")
        self.order = np.load(order_path)  # uint32 permutation of sequence ids
        if total_tokens is None:
            total_tokens = self.tokens.shape[0]
        self.total_tokens = int(total_tokens)
        self.seq_len = seq_len
        self.bos_id = bos_id
        self.ignore_index = ignore_index
        self.vocab_size = int(vocab_size)
        self.unk_id = int(unk_id)
        self.san_batches = 0
        self.san_tokens = 0
        self.n_seqs = self.total_tokens // seq_len
        last = self.total_tokens - self.n_seqs * seq_len
        # manifest: sequence_count = 4,882,813, last_sequence_valid_tokens = 512
        self.n_seqs += 1 if last > 0 else 0
        self.last_valid = last if last > 0 else seq_len
        assert self.n_seqs == self.order.shape[0], (
            f"order length {self.order.shape[0]} != sequence count {self.n_seqs}")

    def __len__(self):
        return len(self.order)

    def batch_positions(self, start, batch_seqs):
        """Sequence ids for training batch #k = order[k*B : (k+1)*B]."""
        return self.order[start:start + batch_seqs]

    def encode_seqs(self, seq_ids):
        """Build (inputs, targets) int64 arrays of shape (N, seq_len)."""
        seq_ids = np.asarray(seq_ids, dtype=np.int64)
        L = self.seq_len
        tgt_pos = seq_ids[:, None] * L + np.arange(L, dtype=np.int64)[None, :]
        valid = tgt_pos < self.total_tokens
        # inputs: positions tgt_pos - 1; global position 0 -> BOS; clamp at EOF
        in_pos = np.where(tgt_pos == 0, 0, tgt_pos - 1)
        in_pos = np.minimum(in_pos, self.total_tokens - 1)
        # cast BEFORE np.where (NEP-50 would otherwise wrap -100 into uint16)
        raw_in = self.tokens[in_pos].astype(np.int64)
        raw_tg = self.tokens[np.minimum(tgt_pos, self.total_tokens - 1)].astype(np.int64)
        # defense-in-depth: out-of-vocab values would crash CUDA cross-entropy
        bad_in = raw_in >= self.vocab_size
        bad_tg = raw_tg >= self.vocab_size
        n_bad = int(bad_in.sum()) + int(bad_tg.sum())
        if n_bad:
            self.san_batches += 1
            self.san_tokens += n_bad
            if self.san_batches <= 20:
                print(f"[data] sanitized {n_bad} OOV token(s) in batch "
                      f"@order[{int(seq_ids[0])}] (cumulative {self.san_tokens})",
                      flush=True)
        inputs = np.where(tgt_pos == 0, self.bos_id,
                          np.where(bad_in, self.unk_id, raw_in)).astype(np.int64)
        targets = np.where(valid & ~bad_tg, raw_tg,
                           self.ignore_index).astype(np.int64)
        return inputs, targets

    def get_batch(self, start, batch_seqs, device="cpu"):
        seq_ids = self.batch_positions(start, batch_seqs)
        inputs, targets = self.encode_seqs(seq_ids)
        return (torch.from_numpy(inputs).to(device),
                torch.from_numpy(targets).to(device))


class SequenceLoader:
    """Resumable sequential loader over global_order5b.npy.
    State = integer position in the order array (nanochat-style resume)."""

    def __init__(self, data, batch_seqs):
        self.data = data
        self.batch_seqs = batch_seqs
        self.pos = 0  # index into self.data.order

    def n_batches(self):
        return (len(self.data) + self.batch_seqs - 1) // self.batch_seqs

    def next_batch(self, device="cpu"):
        assert self.pos < len(self.data), "epoch exhausted (single pass over 5B tokens)"
        b = self.data.get_batch(self.pos, self.batch_seqs, device)
        self.pos += self.batch_seqs
        return b

    def state_dict(self):
        return {"pos": self.pos}

    def load_state_dict(self, sd):
        self.pos = int(sd["pos"])
