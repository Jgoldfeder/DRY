"""Prepare WikiText-103 human reference samples for MAUVE evaluation.

Loads the test split, splits articles into chunks roughly matching the
length distribution of model generations (median ~800 chars, ~250 tokens),
and writes a JSONL file with `text` records.

We use the test split for two reasons:
  (1) it is the held-out portion the WikiText authors validated;
  (2) it is what MAUVE / Pillutla et al. (2021) and follow-ups use.
"""
import json
import re
from pathlib import Path

import numpy as np
from datasets import load_dataset


HEADER_RE = re.compile(r"^\s*=+\s[^=].*\s=+\s*$")


def is_header_row(text: str) -> bool:
    return bool(HEADER_RE.match(text))


def collect_paragraphs(rows) -> list[str]:
    """Collect paragraph rows (skip section headers and blank lines)."""
    paragraphs = []
    for r in rows:
        t = r["text"]
        if not t.strip() or is_header_row(t):
            continue
        paragraphs.append(t.strip())
    return paragraphs


def to_target_length(p: str, target_chars: int = 1000) -> list[str]:
    """If a paragraph is much longer than target, cut it on sentence
    boundaries; if shorter, leave as-is."""
    if len(p) <= int(target_chars * 1.6):
        return [p]
    sentences = re.split(r"(?<=[.!?])\s+", p)
    out, buf, buf_len = [], [], 0
    for s in sentences:
        buf.append(s)
        buf_len += len(s) + 1
        if buf_len >= target_chars:
            out.append(" ".join(buf))
            buf, buf_len = [], 0
    if buf and buf_len >= target_chars // 3:
        out.append(" ".join(buf))
    return out


def main():
    out_path = Path(__file__).resolve().parents[1] / "artifacts" / "wikitext103_reference.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("Loading wikitext-103-raw-v1 test+validation splits...")
    ds_test = load_dataset("wikitext", "wikitext-103-raw-v1", split="test")
    ds_val = load_dataset("wikitext", "wikitext-103-raw-v1", split="validation")
    print(f"  test={len(ds_test)} rows, val={len(ds_val)} rows")

    paragraphs = collect_paragraphs(list(ds_test) + list(ds_val))
    print(f"  {len(paragraphs)} content paragraphs (headers skipped)")

    print("Resizing to ~1000-char chunks (matches generation length)...")
    all_chunks = []
    for p in paragraphs:
        all_chunks.extend(to_target_length(p, target_chars=1000))
    all_chunks = [c for c in all_chunks if 200 <= len(c) <= 4000]
    print(f"  {len(all_chunks)} chunks after length filter")

    rng = np.random.RandomState(42)
    rng.shuffle(all_chunks)

    n_take = min(2000, len(all_chunks))
    sample = all_chunks[:n_take]
    print(f"  Keeping {len(sample)} samples")

    lengths = np.array([len(s) for s in sample])
    print(f"  Char length: median={int(np.median(lengths))}, "
          f"mean={int(np.mean(lengths))}, min={int(lengths.min())}, max={int(lengths.max())}")

    with open(out_path, "w", encoding="utf-8") as f:
        for s in sample:
            f.write(json.dumps({"text": s}, ensure_ascii=False) + "\n")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
