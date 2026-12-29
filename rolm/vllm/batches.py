"""Batches that mix prompts and tokens that are being generated. Prompt tokens keep vLLM's own attention, all others
take ROLM."""
from __future__ import annotations

import dataclasses
from typing import Any, NamedTuple

import torch


class MixedBatch(NamedTuple):
    decode_tokens: torch.Tensor  # positions of the generated tokens in the batch
    decode_metadata: Any  # attention metadata of these requests alone
    prompt_tokens: torch.Tensor
    prompt_metadata: Any


# Fields of vLLM's metadata that describe the whole batch and do not hold for a part of it, with their neutral values.
# Versions of vLLM differ in which of them exist.
_NEUTRAL = {
    "scheduler_metadata": None,
    "prefix_scheduler_metadata": None,
    "causal": True,
    "use_cascade": False,
    "common_prefix_len": 0,
    "cu_prefix_query_lens": None,
    "prefix_kv_lens": None,
    "suffix_kv_lens": None,
    "mm_prefix_query_range_tensor": None,
    "num_decode_reqs": 0,
    "num_prefill_reqs": 0,
    "num_decode_tokens": 0,
    "num_prefill_tokens": 0,
}


def split(metadata: Any, slot_mapping: torch.Tensor) -> MixedBatch | None:
    """The two parts of a mixed batch, or None if all requests are of one kind."""
    starts = metadata.query_start_loc
    counts = starts[1:] - starts[:-1]
    generating = counts == 1
    decodes = int(generating.sum())
    if decodes in (0, counts.numel()):
        return None
    decode, prompt = generating.nonzero().squeeze(1), (~generating).nonzero().squeeze(1)
    decode_tokens = starts[decode].long()
    lengths = counts[prompt].long()
    ends = torch.cumsum(lengths, 0)
    total = int(ends[-1])
    prompt_tokens = torch.repeat_interleave(starts[prompt].long() - (ends - lengths), lengths) + torch.arange(total, device=starts.device)
    present = {field.name for field in dataclasses.fields(metadata)}
    neutral = {name: value for name, value in _NEUTRAL.items() if name in present}

    def part(requests: torch.Tensor, tokens: torch.Tensor, new_starts: torch.Tensor, longest: int) -> Any:
        return dataclasses.replace(
            metadata,
            num_actual_tokens=tokens.numel(),
            max_query_len=longest,
            query_start_loc=new_starts.to(starts.dtype),
            seq_lens=metadata.seq_lens[requests],
            block_table=metadata.block_table[requests],
            slot_mapping=slot_mapping[tokens],
            **neutral,
        )

    return MixedBatch(
        decode_tokens,
        part(decode, decode_tokens, torch.arange(decodes + 1, device=starts.device), 1),
        prompt_tokens,
        part(prompt, prompt_tokens, torch.cat([ends.new_zeros(1), ends]), int(lengths.max())),
    )
