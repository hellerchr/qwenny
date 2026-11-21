"""The draft vocabulary of Inkling 2's DSpark drafter: mtp_draft_vocab_ids.pt in the model directory (an int64 tensor,
the format of HyperQwen's), the 49,152 tokens most frequent (ROWS) over a corpus of text files (code, docs, Danish), the
special tokens first. Drafts outside it are never proposed; every draft is verified exactly, so it changes only how
many drafts are accepted.

    python3 tools/make_draft_vocab_inkling.py <model dir> <corpus files or globs>...
"""
import collections, glob, os, sys

import torch
from tokenizers import Tokenizer

ROWS = int(os.environ.get("ROWS", 49152))
model, pats = sys.argv[1], sys.argv[2:]
tok = Tokenizer.from_file(os.path.join(model, "tokenizer.json"))
vocab = tok.get_vocab_size()
cnt = collections.Counter()
for p in pats:
    for f in glob.glob(p, recursive=True):
        if os.path.isfile(f) and os.path.getsize(f) < 3_000_000:
            try:
                cnt.update(tok.encode(open(f, errors="ignore").read()[:200000]).ids)
            except Exception:
                pass
ids = list(range(200000, vocab))  # the special tokens (the chat format's markers)
ids += [i for i, _ in cnt.most_common() if i < 200000][: ROWS - len(ids)]
seen = set(ids)
ids += [i for i in range(vocab) if i not in seen][: ROWS - len(ids)]
assert len(ids) == ROWS == len(set(ids))
torch.save(torch.tensor(ids, dtype=torch.int64), os.path.join(model, "mtp_draft_vocab_ids.pt"))
print(f"{len(cnt)} distinct tokens counted, {sum(cnt.values())} in all; {ROWS} rows written")
