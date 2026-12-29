# Baselines

The published methods that the ROLM paper compares with, as fast and tested implementations that plug into the same engine as ROLM.
They are written from the papers. No code of the authors' repositories is used. Please cite the original papers when you use them.

```python
llm = LLM(model, hf_overrides={"flashloop": {}})  # the published settings for Huginn
llm = LLM(model, hf_overrides={"wise": {"mass": 0.9}})
```

## Methods

| Name | What it does | Options and defaults |
| --- | --- | --- |
| `wise` | WISE, arXiv 2609.27373. Full attention for the first loops. At the last of them it picks the smallest set of 32-token chunks that holds `mass` of the attention mass of every head. Later loops run a fresh softmax over these chunks only. | `full_loops=12`, `mass=0.95` |
| `flashloop` | FlashLoop, arXiv 2609.29812. Full attention for the first loops. Every later loop keeps the top share of the keys of the previous loop, ranked by their last weights, reads only those and corrects the output of the previous loop for what changed (Eq. 3, 6, 7). The share decays linearly from `first` to `last`; equal values give a constant share. | `full_loops=4`, `first=0.76`, `last=0.10` |
| `streaming` | StreamingLLM, arXiv 2309.17453. Full attention for the first loops, then only the first `sinks` tokens, the last `window` tokens before the current one, and the current one. | `full_loops=4`, `sinks=4`, `window=255` |

The defaults of WISE and FlashLoop are their published settings for Huginn. StreamingLLM has none for looped models, so its defaults are those of the ROLM paper.

The last full loop of WISE and FlashLoop is the source loop (`Step.READ`): it also stores what the later loops need.

## Speed

Time of one decode step of Huginn with 64 requests and 3.7K tokens of context, on an idle A100 80GB, and tokens per second of the whole run. All methods read
the same 16-bit cache.

| method | ms per step | tokens/s |
| --- | --- | --- |
| exact attention | 595 | 61.2 |
| FlashLoop | 363 | 77.3 |
| WISE | 362 | 77.6 |
| FlashLoop, 20% of the keys | 253 | 88.9 |
| StreamingLLM | 195 | 96.7 |
| ROLM | 180 | 98.8 |

`python benchmarks/speed.py --model tomg-group-umd/huginn-0125 --attention wise` measures one row. The settings for 20% of the keys are in [`docs/REPRODUCE.md`](../../docs/REPRODUCE.md).

## Choices that favor the baselines

- The selection runs in the same pass as the full attention of the source loop. WISE gets the mass of every chunk from that pass, FlashLoop its logits.
- No sorting and no packing of the selected keys. The threshold of FlashLoop is found by a bisection, the chunk ranks of WISE by comparison.
- WISE chooses the set for the query of the token that is generated, from its own attention, which is computed in full anyway. The paper averages over a block of queries.
- The token's own key and value change at every loop. FlashLoop removes its old contribution with its old value, so Eq. 7 stays exact.
- No host synchronization and no data-dependent shapes: all methods run inside CUDA graphs.

## Left out

- FlashLoop's token-sparse processing of the prompt and its 4-bit cache. The prompt is processed exactly and the cache is bf16, in every method.
- Models with grouped-query attention and contexts above 4,096 tokens. The kernels need one query head per key-value head. With anything else the engine
  stops with an error, at the start if it captures decode graphs and at the first request with `enforce_eager=True`. Dory2.0 refuses the three options.

## Tests

`pytest tests/test_baselines.py` compares the kernels with the rules in `rolm/baselines/reference.py` (plain PyTorch, close to the equations) loop by
loop, and needs a GPU for that part. A full budget (WISE with `mass=1`, FlashLoop with `first=last=1`) must give exact attention.
