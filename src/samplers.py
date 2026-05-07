"""
DRY and baseline logits processors for the repetition-control benchmark.

Each processor implements the same interface: a transformers LogitsProcessor
that can be instantiated from a config dict.
"""

import torch
import math
import random
from typing import List, Optional, Set, Dict
from transformers import LogitsProcessor


class DRYLogitsProcessor(LogitsProcessor):
    """
    Don't Repeat Yourself: penalizes a token only when generating it would
    extend the current suffix into a continuation already seen in the context.

    For each earlier position i where the suffix ending at i matches the suffix
    ending at the current end of the sequence, the token at i+1 is a candidate
    continuation. The penalty is:
        dry_multiplier * dry_base^(match_length - dry_allowed_length)
    applied only when match_length > dry_allowed_length.

    Sequence breakers halt the suffix match at boundary tokens.
    """

    def __init__(
        self,
        dry_multiplier: float = 0.8,
        dry_base: float = 1.75,
        dry_allowed_length: int = 2,
        dry_sequence_breakers: Optional[List[int]] = None,
        dry_range: int = 0,  # 0 = full context
    ):
        self.multiplier = dry_multiplier
        self.base = dry_base
        self.allowed_length = dry_allowed_length
        self.breaker_ids: Set[int] = set(dry_sequence_breakers or [])
        self.range = dry_range

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.multiplier == 0:
            return scores

        for batch_idx in range(input_ids.shape[0]):
            seq = input_ids[batch_idx].tolist()
            if self.range > 0:
                seq = seq[-self.range:]

            penalties = self._compute_penalties(seq)
            if penalties:
                token_ids = list(penalties.keys())
                penalty_vals = [penalties[t] for t in token_ids]
                idx_tensor = torch.tensor(token_ids, device=scores.device, dtype=torch.long)
                pen_tensor = torch.tensor(penalty_vals, device=scores.device, dtype=scores.dtype)
                scores[batch_idx].scatter_add_(0, idx_tensor, -pen_tensor)

        return scores

    def _compute_penalties(self, seq: List[int]) -> Dict[int, float]:
        """
        For each possible next token, find the longest suffix match and compute penalty.

        Algorithm: for each position i < n-1, walk backwards from (i, n-1) comparing
        tokens. When they match and neither is a breaker, increment match_len.
        If match_len > allowed_length, penalize seq[i+1] as a continuation.
        """
        penalties: Dict[int, float] = {}
        n = len(seq)
        if n < 2:
            return penalties

        for i in range(n - 1):
            # Match the suffix ending at position i against suffix ending at n-1
            match_len = 0
            j = i
            k = n - 1
            while j >= 0 and k > i and seq[j] == seq[k]:
                if seq[j] in self.breaker_ids:
                    break
                match_len += 1
                j -= 1
                k -= 1

            if match_len > self.allowed_length:
                continuation_token = seq[i + 1]
                penalty = self.multiplier * (self.base ** (match_len - self.allowed_length))
                if continuation_token not in penalties or penalties[continuation_token] < penalty:
                    penalties[continuation_token] = penalty

        return penalties


class PlaceboLogitsProcessor(LogitsProcessor):
    """
    Intervention-matched placebo: perturbs logits at a rate and magnitude
    matched to DRY but without suffix-aware logic.

    Randomly selects from top-k tokens and subtracts a penalty drawn from an
    exponential distribution calibrated to DRY's average perturbation.
    """

    def __init__(
        self,
        intervention_rate: float = 0.3,
        mean_penalty: float = 1.0,
        top_k_candidates: int = 20,
        seed: int = 42,
    ):
        self.intervention_rate = intervention_rate
        self.mean_penalty = mean_penalty
        self.top_k_candidates = top_k_candidates
        self.rng = random.Random(seed)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        for batch_idx in range(input_ids.shape[0]):
            if self.rng.random() < self.intervention_rate:
                k = min(self.top_k_candidates, scores.shape[-1])
                _, topk_ids = torch.topk(scores[batch_idx], k)
                num_to_penalize = max(1, self.rng.randint(1, 3))
                indices = self.rng.sample(range(k), min(num_to_penalize, k))
                for idx in indices:
                    penalty = self.rng.expovariate(1.0 / self.mean_penalty)
                    scores[batch_idx, topk_ids[idx]] -= penalty
        return scores


class _PresencePenaltyProcessor(LogitsProcessor):
    """Additive presence penalty: subtract penalty once for each token that appeared."""
    def __init__(self, penalty: float = 0.5):
        self.penalty = penalty

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        for batch_idx in range(input_ids.shape[0]):
            unique_tokens = input_ids[batch_idx].unique()
            scores[batch_idx, unique_tokens] -= self.penalty
        return scores


class _FrequencyPenaltyProcessor(LogitsProcessor):
    """Additive frequency penalty: subtract penalty * count for each token."""
    def __init__(self, penalty: float = 0.5):
        self.penalty = penalty

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        for batch_idx in range(input_ids.shape[0]):
            vocab_size = scores.shape[-1]
            token_counts = torch.bincount(input_ids[batch_idx], minlength=vocab_size)[:vocab_size]
            scores[batch_idx] -= self.penalty * token_counts.float()
        return scores


def get_sequence_breaker_ids(tokenizer, breaker_set: str = "default") -> List[int]:
    """Convert a named breaker set to token IDs for the given tokenizer."""
    if breaker_set == "none":
        return []

    breaker_chars = {
        "default": ["\n", ":", '"', "*"],
        "expanded_chat_aware": ["\n", ":", '"', "*", "<", ">", "|", "[", "]", "###", "##"],
        "task_aware": ["\n", ":", '"', "*", ",", ".", ";"],
    }

    chars = breaker_chars.get(breaker_set, breaker_chars["default"])
    ids = set()
    for ch in chars:
        encoded = tokenizer.encode(ch, add_special_tokens=False)
        ids.update(encoded)
    return list(ids)


def build_sampler_config(method_id: str, params: dict, tokenizer=None) -> tuple:
    """
    Build generation kwargs and custom LogitsProcessors for a given method.
    Returns (gen_kwargs, processors_list).
    """
    gen_kwargs = {}
    processors = []

    if method_id == "none":
        pass

    elif method_id == "repetition_penalty":
        gen_kwargs["repetition_penalty"] = params.get("repetition_penalty", 1.1)

    elif method_id == "presence_penalty":
        processors.append(_PresencePenaltyProcessor(params.get("presence_penalty", 0.5)))

    elif method_id == "frequency_penalty":
        processors.append(_FrequencyPenaltyProcessor(params.get("frequency_penalty", 0.5)))

    elif method_id == "presence_frequency":
        processors.append(_PresencePenaltyProcessor(params.get("presence_penalty", 0.5)))
        processors.append(_FrequencyPenaltyProcessor(params.get("frequency_penalty", 0.5)))

    elif method_id == "no_repeat_ngram":
        gen_kwargs["no_repeat_ngram_size"] = params.get("no_repeat_ngram_size", 6)

    elif method_id == "dry":
        breaker_set = params.get("dry_sequence_breakers", "default")
        breaker_ids = get_sequence_breaker_ids(tokenizer, breaker_set) if tokenizer else []
        dry_range = params.get("repetition_penalty_range", 0)
        if dry_range == "full":
            dry_range = 0
        processors.append(DRYLogitsProcessor(
            dry_multiplier=params.get("dry_multiplier", 0.8),
            dry_base=params.get("dry_base", 1.75),
            dry_allowed_length=params.get("dry_allowed_length", 2),
            dry_sequence_breakers=breaker_ids,
            dry_range=int(dry_range),
        ))

    elif method_id == "placebo_intervention_matched":
        processors.append(PlaceboLogitsProcessor(
            intervention_rate=params.get("intervention_rate", 0.3),
            mean_penalty=params.get("mean_penalty", 1.0),
            seed=params.get("seed", 42),
        ))

    elif method_id == "practical_tuned_stack":
        gen_kwargs["repetition_penalty"] = params.get("repetition_penalty", 1.05)
        if "presence_penalty" in params:
            processors.append(_PresencePenaltyProcessor(params["presence_penalty"]))
        if "frequency_penalty" in params:
            processors.append(_FrequencyPenaltyProcessor(params["frequency_penalty"]))

    elif method_id == "contrastive_decoding":
        # Contrastive decoding (Li et al., 2023): penalize tokens favored by
        # amateur (small) model relative to expert (main) model.
        # We implement this as a LogitsProcessor that takes pre-computed amateur logits.
        # The amateur model is loaded separately in the runner.
        # alpha controls the confidence threshold, beta controls penalty weight.
        pass  # Handled specially in runner via ContrastiveDecodingWrapper

    elif method_id == "dry_plus_light_rep":
        breaker_set = params.get("dry_sequence_breakers", "default")
        breaker_ids = get_sequence_breaker_ids(tokenizer, breaker_set) if tokenizer else []
        processors.append(DRYLogitsProcessor(
            dry_multiplier=params.get("dry_multiplier", 0.8),
            dry_base=params.get("dry_base", 1.75),
            dry_allowed_length=params.get("dry_allowed_length", 2),
            dry_sequence_breakers=breaker_ids,
        ))
        gen_kwargs["repetition_penalty"] = params.get("repetition_penalty", 1.02)

    return gen_kwargs, processors
