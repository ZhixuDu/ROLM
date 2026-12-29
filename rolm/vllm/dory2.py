"""ROLM for Nemotron-Labs Dory2.0 in the vLLM branch that supports this model (vllm-project/vllm pull request 69214).

`hf_overrides={"rolm": {}, "recurrent_kv_cache_mode": "last_loop", "n_recurrent_loops": 4}` turns ROLM on.

- ROLM needs the key-value cache that all loops share, so `recurrent_kv_cache_mode` must be "last_loop".
- It replaces the attention of the looped full-attention layers for tokens that are being generated, also in batches that
  mix them with prompts. Prompt tokens keep the attention of the branch.
- Requests may ask for fewer loops than the engine runs. The branch drops what a finished token computes, with ROLM as
  without it.
- Importing this file patches the classes of the branch. The plug-in names it as the home of the model, so that happens only
  in processes that load a Dory2.0 model.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from vllm.config import VllmConfig
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.models import dory2

from rolm.config import Step
from rolm.reuse import METHODS, LoopAttention, PagedCache, from_config
from rolm.vllm import batches, engine

_ORIGINAL = {
    "model_init": dory2.Dory2Model.__init__,
    "run": dory2.Dory2Model._run,
    "loop": dory2.Dory2Loop.forward,
    "attention": dory2.Dory2Attention.forward,
}


@dataclass
class _Loops:
    """The method of one model and the loop that it runs now. Set on the model, its loops and its attention layers."""

    method: LoopAttention
    loop: int | None = None


def _method_for(vllm_config: VllmConfig) -> LoopAttention | None:
    config = vllm_config.model_config.hf_config
    if others := [name for name in METHODS if name != "rolm" and getattr(config, name, None) is not None]:
        raise ValueError(f"Dory2.0 runs with exact attention or with ROLM, got {others}")  # the baseline kernels need equal head counts
    options = getattr(config, "rolm", None)
    if options is None:
        return None
    engine.check_arguments(vllm_config)
    if config.recurrent_kv_cache_mode != "last_loop":
        raise ValueError(
            'ROLM needs the key-value cache that all loops share: set recurrent_kv_cache_mode="last_loop" '
            f"(got {config.recurrent_kv_cache_mode!r})"
        )
    if isinstance(options, Mapping):
        # The paper reads once, at the first loop, for this model: with four loops a second read costs more time than it saves.
        config.rolm = {"reads": [1], **options}
    return from_config(config, config.n_recurrent_loops)


def _model_init(self: dory2.Dory2Model, *, vllm_config: VllmConfig, prefix: str = "") -> None:
    method = _method_for(vllm_config)
    _ORIGINAL["model_init"](self, vllm_config=vllm_config, prefix=prefix)
    if method is None:
        return
    loops = _Loops(method)
    for module in self.modules():
        if isinstance(module, (dory2.Dory2Model, dory2.Dory2Loop, dory2.Dory2Attention)):
            module.rolm = loops
        if isinstance(module, dory2.Dory2Attention):
            engine.check_backend(module.attn[0])


def _run(self: dory2.Dory2Model, *args, **kwargs) -> torch.Tensor:
    loops = getattr(self, "rolm", None)
    if loops is not None:
        loops.method.reset()
    return _ORIGINAL["run"](self, *args, **kwargs)


# The branch copies this function for every loop stage when it builds the model, so it must be a plain function without a closure.
def _loop_forward(self: dory2.Dory2Loop, state: torch.Tensor, input_h: torch.Tensor, loop_counts: torch.Tensor) -> torch.Tensor:
    loops = getattr(self, "rolm", None)
    if loops is None:
        return _ORIGINAL["loop"](self, state, input_h, loop_counts)
    loops.loop = self.loop
    try:
        return _ORIGINAL["loop"](self, state, input_h, loop_counts)
    finally:
        loops.loop = None


def _attention_forward(
    self: dory2.Dory2Attention, hidden_states: torch.Tensor, cache_index: int = 0, active: torch.Tensor | None = None
) -> torch.Tensor:
    loops = getattr(self, "rolm", None)
    if loops is None or loops.loop is None or self.stash is None or loops.method.plan[loops.loop] is Step.EXACT:
        return _ORIGINAL["attention"](self, hidden_states, cache_index, active)
    layer = self.attn[cache_index]
    metadata, _, kv_cache, slot_mapping = get_attention_context(layer.layer_name)
    if metadata is None or slot_mapping is None:
        return _ORIGINAL["attention"](self, hidden_states, cache_index, active)
    mixed = None if metadata.max_query_len == 1 else batches.split(metadata, slot_mapping)
    if metadata.max_query_len != 1 and mixed is None:  # prompts alone
        return _ORIGINAL["attention"](self, hidden_states, cache_index, active)
    qkv, _ = self.qkv_proj(hidden_states)
    q, kv = qkv.split([self.q_size, 2 * self.kv_size], dim=-1)
    stash = self.stash[: kv.shape[0]]
    kv = torch.where(active.unsqueeze(-1), kv, stash)
    stash.copy_(kv)
    k, v = kv.split([self.kv_size, self.kv_size], dim=-1)
    tokens, dim = q.shape[0], self.head_dim
    q = q.view(tokens, self.num_heads, dim)
    k = k.view(tokens, self.num_kv_heads, dim)
    v = v.view(tokens, self.num_kv_heads, dim)
    layer.impl.do_kv_cache_update(layer, k, v, kv_cache, slot_mapping)
    keys, values = kv_cache.transpose(1, 2).split(dim, dim=-1)
    out = torch.zeros_like(q)

    def attend(token_metadata, queries: torch.Tensor, result: torch.Tensor) -> None:
        requests = token_metadata.query_start_loc.shape[0] - 1
        cache = PagedCache(keys, values, token_metadata.block_table, token_metadata.seq_lens, layer.impl.scale)
        loops.method.attend(self, loops.loop, queries[:requests], cache, result[:requests])

    if mixed is None:
        attend(metadata, q, out)
    else:
        prompt = mixed.prompt_tokens
        prompt_out = torch.empty_like(q[prompt])
        layer.impl.forward(layer, q[prompt], k[prompt], v[prompt], kv_cache, mixed.prompt_metadata, prompt_out)
        out[prompt] = prompt_out
        generated = torch.zeros_like(q[mixed.decode_tokens])
        attend(mixed.decode_metadata, q[mixed.decode_tokens], generated)
        out[mixed.decode_tokens] = generated
    return self.o_proj(out.view(tokens, self.num_heads * dim))[0]


dory2.Dory2Model.__init__ = _model_init
dory2.Dory2Model._run = _run
dory2.Dory2Loop.forward = _loop_forward
dory2.Dory2Attention.forward = _attention_forward

Dory2ForCausalLM = dory2.Dory2ForCausalLM  # vLLM loads the model through this name, so this file is imported first
