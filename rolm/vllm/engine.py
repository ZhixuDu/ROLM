"""What a method such as ROLM needs from vLLM. Both adapters check it when they build the model."""
from __future__ import annotations

from typing import Any

import torch
from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl


def check_arguments(vllm_config: Any) -> None:
    """Raises an error that names every engine argument to change."""
    compilation = vllm_config.compilation_config
    needed = []
    if compilation.mode != 0 or compilation.cudagraph_mode.name not in ("NONE", "FULL_DECODE_ONLY"):
        needed.append('compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"} (or enforce_eager=True)')
    if vllm_config.parallel_config.tensor_parallel_size != 1:
        needed.append("tensor_parallel_size=1")
    if vllm_config.cache_config.cache_dtype != "auto" or vllm_config.model_config.dtype not in (torch.bfloat16, torch.float16):
        needed.append('dtype="bfloat16" (or "float16") and kv_cache_dtype="auto"')
    if vllm_config.speculative_config is not None:
        needed.append("speculative_config=None")
    if needed:
        raise ValueError("ROLM needs these engine arguments: " + "; ".join(needed))


def check_backend(attention: Any) -> None:
    """The adapters read the attention metadata and the paged cache of vLLM's FlashAttention backend."""
    if not isinstance(attention.impl, FlashAttentionImpl):
        raise ValueError('ROLM needs these engine arguments: attention_config={"backend": "FLASH_ATTN"}')
