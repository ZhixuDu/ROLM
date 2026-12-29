"""The parts of the vLLM plug-in that need no engine: what it does to a process that loads it, and the split of mixed batches."""
from __future__ import annotations

import dataclasses
import importlib.util
import subprocess
import sys

import pytest
import torch

from rolm.vllm.batches import split


@pytest.mark.skipif(importlib.util.find_spec("vllm") is None, reason="needs vLLM")
def test_the_plugin_does_not_start_cuda():
    """vLLM forks its engine process only while CUDA is untouched. A plug-in that starts CUDA breaks scripts without a main guard."""
    code = "import torch\nfrom vllm.plugins import load_general_plugins\nload_general_plugins()\nassert not torch.cuda.is_initialized()"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]


@dataclasses.dataclass
class Metadata:
    """The fields of vLLM's attention metadata that `split` sets, and one that it has to reset."""

    num_actual_tokens: int
    max_query_len: int
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    use_cascade: bool = True


def batch(counts: list[int]) -> Metadata:
    """Requests with `counts` tokens each in this batch. Request i has 100 + i tokens in the cache and slots that count up."""
    starts = torch.tensor([0, *counts]).cumsum(0).int()
    requests, tokens = len(counts), sum(counts)
    pages = 10 * torch.arange(requests)[:, None] + torch.arange(3)
    return Metadata(tokens, max(counts), starts, 100 + torch.arange(requests), pages, 1000 + torch.arange(tokens))


@pytest.mark.parametrize("counts", [[1, 1, 1], [5], [4, 7]])
def test_a_batch_of_one_kind_is_not_split(counts):
    metadata = batch(counts)
    assert split(metadata, metadata.slot_mapping) is None


def test_a_mixed_batch_is_split_into_generated_tokens_and_prompt_tokens():
    metadata = batch([1, 3, 1, 2])
    mixed = split(metadata, metadata.slot_mapping)
    assert mixed.decode_tokens.tolist() == [0, 4]
    assert mixed.prompt_tokens.tolist() == [1, 2, 3, 5, 6]
    for part, requests, tokens, starts, longest in [
        (mixed.decode_metadata, [0, 2], mixed.decode_tokens, [0, 1, 2], 1),
        (mixed.prompt_metadata, [1, 3], mixed.prompt_tokens, [0, 3, 5], 3),
    ]:
        assert part.query_start_loc.tolist() == starts
        assert part.query_start_loc.dtype == metadata.query_start_loc.dtype
        assert (part.num_actual_tokens, part.max_query_len) == (len(tokens), longest)
        assert part.seq_lens.tolist() == [100 + r for r in requests]
        assert torch.equal(part.block_table, metadata.block_table[requests])
        assert part.slot_mapping.tolist() == [1000 + t for t in tokens.tolist()]
        assert not part.use_cascade
