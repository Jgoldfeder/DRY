"""
Metric computation for the DRY benchmark.

Implements all metric groups from the experiment plan:
1. Loop metrics (SER@L, MMSL, Rep-4, Rep-8, loop-free length)
2. Loop-origin metrics (prompt-echo, self-loop)
3. Copy-fidelity metrics
4. Quality metrics (Distinct-4, compression ratio)
5. Structure-preservation metrics
6. Negative-control metrics
"""

from collections import Counter
from typing import List, Optional, Dict, Any, Tuple
import math


def compute_ngram_repetition(token_ids: List[int], n: int) -> float:
    """Fraction of n-grams that are repeated."""
    if len(token_ids) < n:
        return 0.0
    ngrams = [tuple(token_ids[i:i+n]) for i in range(len(token_ids) - n + 1)]
    if not ngrams:
        return 0.0
    counts = Counter(ngrams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return repeated / len(ngrams)


def compute_ser_at_l(token_ids: List[int], prompt_token_ids: List[int], threshold: int = 4) -> float:
    """
    Suffix Extension Rate at threshold L.
    Fraction of decoding steps where the sampled token extends a previously
    seen suffix of length >= L.
    """
    full_context = list(prompt_token_ids) + list(token_ids)
    prompt_len = len(prompt_token_ids)
    gen_len = len(token_ids)

    if gen_len == 0:
        return 0.0

    extension_count = 0

    for step in range(gen_len):
        pos = prompt_len + step  # position in full context
        # Check: does the suffix ending at pos match any earlier suffix?
        max_match = _longest_suffix_match(full_context, pos)
        if max_match >= threshold:
            extension_count += 1

    return extension_count / gen_len


def compute_mmsl(token_ids: List[int], prompt_token_ids: List[int]) -> int:
    """Maximum Matched Suffix Length in the generated sample."""
    full_context = list(prompt_token_ids) + list(token_ids)
    prompt_len = len(prompt_token_ids)
    gen_len = len(token_ids)

    max_match = 0
    for step in range(gen_len):
        pos = prompt_len + step
        match = _longest_suffix_match(full_context, pos)
        max_match = max(max_match, match)

    return max_match


def _longest_suffix_match(seq: List[int], pos: int) -> int:
    """Find the longest suffix ending at `pos` that also occurs ending at some earlier position."""
    best = 0
    for earlier_end in range(pos):
        match_len = 0
        i = earlier_end
        j = pos
        while i >= 0 and j >= 0 and seq[i] == seq[j] and i != j:
            match_len += 1
            i -= 1
            j -= 1
            # Safety: don't let matches overlap
            if j <= earlier_end:
                break
        best = max(best, match_len)
        # Early exit optimization
        if best >= pos + 1:
            break
    return best


def compute_loop_free_length(token_ids: List[int], prompt_token_ids: List[int], threshold: int = 4) -> int:
    """Number of tokens before the first loop event crossing the threshold."""
    full_context = list(prompt_token_ids) + list(token_ids)
    prompt_len = len(prompt_token_ids)

    for step in range(len(token_ids)):
        pos = prompt_len + step
        match = _longest_suffix_match(full_context, pos)
        if match >= threshold:
            return step

    return len(token_ids)


def compute_loop_origin(token_ids: List[int], prompt_token_ids: List[int], threshold: int = 4) -> Dict[str, float]:
    """
    Separate prompt-echo loops from self-generated loops.
    Returns rates for each type.
    """
    full_context = list(prompt_token_ids) + list(token_ids)
    prompt_len = len(prompt_token_ids)
    gen_len = len(token_ids)

    if gen_len == 0:
        return {"prompt_echo_rate": 0.0, "self_loop_rate": 0.0}

    prompt_echo = 0
    self_loop = 0

    for step in range(gen_len):
        pos = prompt_len + step

        # Check for matches ending before prompt_len (prompt echo)
        best_prompt = 0
        for earlier_end in range(min(pos, prompt_len)):
            match_len = 0
            i = earlier_end
            j = pos
            while i >= 0 and j >= 0 and seq_match(full_context, i, j):
                match_len += 1
                i -= 1
                j -= 1
                if j <= earlier_end:
                    break
            best_prompt = max(best_prompt, match_len)

        # Check for matches ending in generated portion
        best_self = 0
        for earlier_end in range(prompt_len, pos):
            match_len = 0
            i = earlier_end
            j = pos
            while i >= 0 and j >= 0 and full_context[i] == full_context[j] and i != j:
                match_len += 1
                i -= 1
                j -= 1
                if j <= earlier_end:
                    break
            best_self = max(best_self, match_len)

        if best_prompt >= threshold:
            prompt_echo += 1
        if best_self >= threshold:
            self_loop += 1

    return {
        "prompt_echo_rate": prompt_echo / gen_len,
        "self_loop_rate": self_loop / gen_len,
    }


def seq_match(seq, i, j):
    return i >= 0 and j >= 0 and i != j and seq[i] == seq[j]


def compute_copy_metrics(generated_text: str, target_text: str) -> Dict[str, float]:
    """Exact copy fidelity metrics."""
    # Clean up
    gen_clean = generated_text.strip()
    target_clean = target_text.strip()

    # Exact match
    exact = 1.0 if gen_clean == target_clean or target_clean in gen_clean else 0.0

    # Normalized edit distance
    ned = _normalized_edit_distance(gen_clean, target_clean)

    return {
        "exact_span_accuracy": exact,
        "normalized_edit_distance": ned,
    }


def _normalized_edit_distance(s1: str, s2: str) -> float:
    """Levenshtein distance normalized by target length."""
    if not s2:
        return 1.0 if s1 else 0.0

    m, n = len(s1), len(s2)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            if s1[i-1] == s2[j-1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j-1])
            prev = temp

    return dp[n] / len(s2)


def compute_distinct_n(token_ids: List[int], n: int = 4) -> float:
    """Distinct-N: ratio of unique n-grams to total n-grams."""
    if len(token_ids) < n:
        return 1.0
    ngrams = [tuple(token_ids[i:i+n]) for i in range(len(token_ids) - n + 1)]
    if not ngrams:
        return 1.0
    return len(set(ngrams)) / len(ngrams)


def compute_compression_ratio(text: str) -> float:
    """Compression ratio as diversity proxy (lower = more repetitive)."""
    import zlib
    if not text:
        return 1.0
    encoded = text.encode("utf-8")
    compressed = zlib.compress(encoded)
    return len(compressed) / len(encoded)


def compute_structure_metrics(text: str) -> Dict[str, float]:
    """Structure preservation metrics."""
    lines = text.split("\n")
    total_chars = len(text)

    return {
        "newline_rate": text.count("\n") / max(total_chars, 1),
        "line_count": len(lines),
        "has_bullet_points": float(any(l.strip().startswith(("- ", "* ", "• ")) for l in lines)),
        "has_numbered_list": float(any(l.strip()[:3].rstrip(".):") .isdigit() for l in lines if l.strip())),
        "has_quotes": float('"' in text or "'" in text),
        "has_code_block": float("```" in text),
        "mean_line_length": sum(len(l) for l in lines) / max(len(lines), 1),
    }


def compute_output_metrics(text: str, token_ids: List[int], finish_reason: str = "unknown") -> Dict[str, Any]:
    """Output shape metrics."""
    return {
        "generated_length_tokens": len(token_ids),
        "generated_length_chars": len(text),
        "finish_reason": finish_reason,
    }


def compute_all_metrics(
    generated_text: str,
    generated_token_ids: List[int],
    prompt_text: str,
    prompt_token_ids: List[int],
    copy_target: Optional[str] = None,
    finish_reason: str = "unknown",
    ser_threshold: int = 4,
) -> Dict[str, Any]:
    """Compute all metrics for a single generation."""
    metrics = {}

    # Loop metrics
    metrics["ser_at_4"] = compute_ser_at_l(generated_token_ids, prompt_token_ids, threshold=4)
    metrics["ser_at_8"] = compute_ser_at_l(generated_token_ids, prompt_token_ids, threshold=8)
    metrics["mmsl"] = compute_mmsl(generated_token_ids, prompt_token_ids)
    metrics["rep_4"] = compute_ngram_repetition(generated_token_ids, 4)
    metrics["rep_8"] = compute_ngram_repetition(generated_token_ids, 8)
    metrics["loop_free_length"] = compute_loop_free_length(generated_token_ids, prompt_token_ids, threshold=4)

    # Loop origin
    origin = compute_loop_origin(generated_token_ids, prompt_token_ids, threshold=4)
    metrics.update(origin)

    # Quality
    metrics["distinct_4"] = compute_distinct_n(generated_token_ids, 4)
    metrics["compression_ratio"] = compute_compression_ratio(generated_text)

    # Structure
    struct = compute_structure_metrics(generated_text)
    metrics.update(struct)

    # Copy fidelity
    if copy_target:
        copy_m = compute_copy_metrics(generated_text, copy_target)
        metrics.update(copy_m)

    # Output shape
    out = compute_output_metrics(generated_text, generated_token_ids, finish_reason)
    metrics.update(out)

    return metrics
