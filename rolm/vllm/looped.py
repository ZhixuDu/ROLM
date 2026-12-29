"""Looped language models for vLLM: Huginn-0125, Recurrent-OLMo-2 and Recurrent-Llama-3.2.

The model runs the prelude once, the core layers `config.mean_recurrence` times and the coda once. All loops of a core layer share one
key-value cache. The first loop starts from a zero state. Without a method every loop uses vLLM's exact attention. A method such as ROLM
(`hf_overrides={"rolm": {}}`) takes over the attention of the tokens that are being generated, as `rolm.reuse.LoopAttention` describes.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from enum import Enum
from functools import partial
from typing import Any, NamedTuple

import torch
from torch import nn
from vllm.attention.layer import Attention
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backends.fa_utils import reshape_and_cache_flash

from rolm.config import Step
from rolm.reuse import LoopAttention, PagedCache, from_config
from rolm.vllm import engine
from rolm.vllm.batches import MixedBatch, split

Attend = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]  # (query, key, value), all [tokens, heads * dim] -> output


class Routed(NamedTuple):
    """The tokens that a method takes in the current batch."""

    metadata: Any  # attention metadata of these tokens: one per request
    mixed: MixedBatch | None  # set if the batch also holds prompt tokens, which keep exact attention


def _exact(attn: Attention, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, metadata: Any) -> torch.Tensor:
    """vLLM's attention for these tokens under this metadata, which may describe only a part of the batch."""
    out = torch.empty(q.shape[0], attn.num_heads * attn.head_size, dtype=q.dtype, device=q.device)
    attn.impl.forward(
        attn, q.view(-1, attn.num_heads, attn.head_size), k.view(-1, attn.num_kv_heads, attn.head_size),
        v.view(-1, attn.num_kv_heads, attn.head_size), attn.kv_cache[get_forward_context().virtual_engine], metadata,
        output=out.view(-1, attn.num_heads, attn.head_size))
    return out


class Family(Enum):
    HUGINN = "huginn"  # post-norm sandwich layers, query and key bias, interleaved rotary embedding
    OLMO = "olmo"  # post-norm layers, query and key norm
    LLAMA = "llama"  # pre-norm layers, no query and key norm, Llama 3 rotary scaling

    @staticmethod
    def of(config) -> Family:
        if config.qk_bias:
            return Family.HUGINN
        return Family.LLAMA if getattr(config, "rope_scaling", None) else Family.OLMO


class Projection(nn.Module):
    """Query, key and value projections with the family's norm or bias and rotary embedding, then the output projection."""

    def __init__(self, config, family: Family) -> None:
        super().__init__()
        self.family = family
        self.q_size = config.num_attention_heads * config.head_dim
        self.kv_size = config.num_key_value_heads * config.head_dim
        self.Wqkv = nn.Linear(config.n_embd, self.q_size + 2 * self.kv_size, bias=False)
        self.proj = nn.Linear(self.q_size, config.n_embd, bias=False)
        if family is Family.OLMO:
            self.q_norm = RMSNorm(self.q_size, eps=config.norm_eps)
            self.k_norm = RMSNorm(self.kv_size, eps=config.norm_eps)
        if family is Family.HUGINN:
            self.qk_bias = nn.Parameter(torch.zeros(2, 1, config.num_attention_heads, config.head_dim))
        rope = {"rope_type": "default", "rope_theta": float(config.rope_base)}
        if family is Family.LLAMA:
            rope = dict(config.rope_scaling, rope_theta=float(config.rope_theta))
        self.rotary_emb = get_rope(
            config.head_dim, max_position=getattr(config, "max_position_embeddings", None) or config.block_size,
            is_neox_style=family is not Family.HUGINN, rope_parameters=rope)

    def forward(self, positions: torch.Tensor, x: torch.Tensor, attend: Attend) -> torch.Tensor:
        q, k, v = self.Wqkv(x).split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        if self.family is Family.OLMO:
            q, k = self.q_norm(q), self.k_norm(k)
        if self.family is Family.HUGINN:
            q = q + self.qk_bias[0].reshape(-1).to(q.dtype)
            k = k + self.qk_bias[1].reshape(-1).to(k.dtype)
        q, k = self.rotary_emb(positions, q, k)
        return self.proj(attend(q, k, v))


class MLP(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.fc = nn.Linear(config.n_embd, 2 * config.intermediate_size, bias=False)
        self.act = SiluAndMul()
        self.proj = nn.Linear(config.intermediate_size, config.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.act(self.fc(x)))


class Layer(nn.Module):
    """One transformer layer of the family. Huginn has four norms, the others two."""

    def __init__(self, config, family: Family) -> None:
        super().__init__()
        self.family = family
        self.norm_1 = RMSNorm(config.n_embd, eps=config.norm_eps)
        self.attn = Projection(config, family)
        self.norm_2 = RMSNorm(config.n_embd, eps=config.norm_eps)
        self.mlp = MLP(config)
        if family is Family.HUGINN:
            self.norm_3 = RMSNorm(config.n_embd, eps=config.norm_eps)
            self.norm_4 = RMSNorm(config.n_embd, eps=config.norm_eps)

    def forward(self, positions: torch.Tensor, x: torch.Tensor, attend: Attend) -> torch.Tensor:
        if self.family is Family.HUGINN:
            x = self.norm_2(self.attn(positions, self.norm_1(x), attend) + x)
            return self.norm_4(self.mlp(self.norm_3(x)) + x)
        if self.family is Family.LLAMA:
            x = x + self.attn(positions, self.norm_1(x), attend)
            return x + self.mlp(self.norm_2(x))
        x = x + self.norm_1(self.attn(positions, x, attend))
        return x + self.norm_2(self.mlp(x))


class RavenForCausalLM(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        family = Family.of(config)
        self.loops = int(config.mean_recurrence)
        self.method: LoopAttention | None = from_config(config, self.loops)
        if self.method is not None:
            engine.check_arguments(vllm_config)
        n_prelude, n_core, n_coda = config.n_layers_in_prelude, config.n_layers_in_recurrent_block, config.n_layers_in_coda
        path = f"{prefix}.transformer" if prefix else "transformer"
        self.transformer = nn.ModuleDict(dict(
            wte=VocabParallelEmbedding(config.padded_vocab_size, config.n_embd, prefix=f"{path}.wte"),
            prelude=nn.ModuleList(Layer(config, family) for _ in range(n_prelude)),
            adapter=nn.Linear(2 * config.n_embd, config.n_embd, bias=bool(config.bias)),
            core_block=nn.ModuleList(Layer(config, family) for _ in range(n_core)),
            coda=nn.ModuleList(Layer(config, family) for _ in range(n_coda)),
            ln_f=RMSNorm(config.n_embd, eps=config.norm_eps),
        ))
        # vLLM binds a cache to each attention module by the one integer in its name
        caches = [Attention(
            config.num_attention_heads, config.head_dim, config.head_dim**-0.5, num_kv_heads=config.num_key_value_heads,
            cache_config=vllm_config.cache_config, quant_config=vllm_config.quant_config, prefix=f"kvlayers.{k}.attn")
            for k in range(n_prelude + n_core + n_coda)]
        self.kv_prelude = nn.ModuleList(caches[:n_prelude])
        self.kv_core = nn.ModuleList(caches[n_prelude:n_prelude + n_core])
        self.kv_coda = nn.ModuleList(caches[n_prelude + n_core:])
        if self.method is not None:
            engine.check_backend(caches[0])
        self.embed_scale = float(config.init_values.get("embed_scale", 1.0))
        self.lm_head = ParallelLMHead(config.padded_vocab_size, config.n_embd, prefix="lm_head")
        self.logits_processor = LogitsProcessor(config.padded_vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.transformer.wte(input_ids)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, intermediate_tensors: IntermediateTensors | None = None,
                inputs_embeds: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
        t = self.transformer
        e = inputs_embeds if inputs_embeds is not None else t.wte(input_ids)
        if self.embed_scale != 1.0:
            e = e * self.embed_scale
        for layer, cache in zip(t.prelude, self.kv_prelude):
            e = layer(positions, e, cache)
        x = torch.zeros_like(e)
        batch = self._routed_batch()
        for loop in range(self.loops):
            step = self.method.plan[loop] if batch is not None else Step.EXACT
            x = t.adapter(torch.cat([x, e], dim=-1))
            for i, (layer, cache) in enumerate(zip(t.core_block, self.kv_core)):
                x = layer(positions, x, cache if step is Step.EXACT else partial(self._route, cache, loop, i, batch))
        for layer, cache in zip(t.coda, self.kv_coda):
            x = layer(positions, x, cache)
        return t.ln_f(x)

    def _routed_batch(self) -> Routed | None:
        """Starts a forward pass of the method and tells which tokens it takes, or None if all tokens use exact attention."""
        if self.method is None:
            return None
        self.method.reset()
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, dict):
            metadata = metadata.get(self.kv_core[0].layer_name)
        if metadata is None:
            return None
        if metadata.max_query_len == 1:
            return Routed(metadata, None)
        mixed = split(metadata, metadata.slot_mapping)
        return None if mixed is None else Routed(mixed.decode_metadata, mixed)

    def _route(self, cache: Attention, loop: int, layer: int, batch: Routed, q: torch.Tensor, k: torch.Tensor,
               v: torch.Tensor) -> torch.Tensor:
        if batch.mixed is None:
            return self._attend_generated(cache, loop, layer, batch.metadata, q, k, v)
        mixed = batch.mixed
        prompt, generated = mixed.prompt_tokens, mixed.decode_tokens
        out = torch.zeros(q.shape[0], cache.num_heads * cache.head_size, dtype=q.dtype, device=q.device)
        out[prompt] = _exact(cache, q[prompt], k[prompt], v[prompt], mixed.prompt_metadata)
        out[generated] = self._attend_generated(cache, loop, layer, mixed.decode_metadata, q[generated], k[generated], v[generated])
        return out

    def _attend_generated(self, attn: Attention, loop: int, layer: int, metadata, q, k, v) -> torch.Tensor:
        """Stores the key and value of each generated token and lets the method attend. One token per request."""
        tokens, heads, dim = q.shape[0], attn.num_heads, attn.head_size
        keys, values = attn.kv_cache[get_forward_context().virtual_engine].unbind(0)
        reshape_and_cache_flash(
            k.view(tokens, attn.num_kv_heads, dim), v.view(tokens, attn.num_kv_heads, dim), keys, values, metadata.slot_mapping,
            attn.impl.kv_cache_dtype, attn._k_scale, attn._v_scale)
        requests = metadata.query_start_loc.shape[0] - 1  # a padded decode graph has more tokens than requests
        out = torch.zeros(tokens, heads * dim, dtype=q.dtype, device=q.device)
        cache = PagedCache(keys, values, metadata.block_table, metadata.seq_lens, attn.impl.scale)
        self.method.attend(layer, loop, q.view(tokens, heads, dim)[:requests], cache, out.view(tokens, heads, dim)[:requests])
        return out

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded = set()
        for name, weight in weights:
            if name == "freqs_cis":  # Huginn stores its rotary table, vLLM computes its own
                continue
            if name not in params:
                raise KeyError(f"unexpected checkpoint tensor {name}")
            param = params[name]
            getattr(param, "weight_loader", default_weight_loader)(param, weight)
            loaded.add(name)
        if missing := set(params) - loaded:
            raise KeyError(f"missing checkpoint tensors: {sorted(missing)[:8]}")
        return loaded
