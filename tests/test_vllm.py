"""Looped models in vLLM: pass-key answers with exact attention and with ROLM, the engine checks, and the plug-in entry point.

Every engine runs in a subprocess, because an engine does not give its GPU memory back inside one process. The tests skip
without a GPU or without vLLM. Models come from the Hugging Face cache or are downloaded.
"""
from __future__ import annotations

import functools
import importlib.util
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = [pytest.mark.gpu, pytest.mark.engine]

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "generate.py"
MODELS = {
    "llama": ("smcleish/Recurrent-Llama-3.2-train-recurrence-32", "a5f6f126e9d9302445346844f1d7d29d111a06eb"),
    "olmo": ("smcleish/Recurrent-OLMo-2-0425-train-recurrence-32", "e1208e9af61d9e2fe1be95857e3490efb524294f"),
}
REQUESTS, PROMPT_TOKENS = 6, 2000
LOOPS = 32
MEMORY = 7 * 2**30  # bytes of the card that an engine may use
DECODE_GRAPHS = {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}

# The engine has to find the plug-in through the entry point. The script imports rolm only to note the loops that a method runs.
SCRIPT = textwrap.dedent("""
    import importlib.util, json, os, sys
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    spec = importlib.util.spec_from_file_location("generate", sys.argv[2])
    generate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generate)
    job = json.loads(sys.argv[1])
    import torch
    from vllm import LLM, SamplingParams
    assert "rolm" not in sys.modules
    from rolm.reuse import Reuse
    attend, loops = Reuse.attend, set()
    def noted(self, layer, loop, *tensors):
        loops.add(loop)
        attend(self, layer, loop, *tensors)
    Reuse.attend = noted
    llm = LLM(model=job["model"], revision=job["revision"], trust_remote_code=True, dtype="bfloat16", max_model_len=job["tokens"] + 128,
              max_num_seqs=job["requests"], max_num_batched_tokens=2048, hf_overrides=job["overrides"],
              gpu_memory_utilization=min(0.9, job["memory"] / torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory), **job["engine"])
    keys, prompts = generate.passkey_prompts(llm, job["requests"], job["tokens"])
    outputs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=12), use_tqdm=False)
    print("RESULT " + json.dumps({"keys": keys, "texts": [o.outputs[0].text for o in outputs], "loops": sorted(loops)}))
""")


def _available() -> bool:
    if importlib.util.find_spec("vllm") is None:
        return False
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


if not _available():
    pytest.skip("needs vLLM and a CUDA GPU", allow_module_level=True)
if importlib.util.find_spec("vllm.attention") is None:
    pytest.skip("needs vLLM 0.14.1, the branch for Dory2.0 is another version", allow_module_level=True)


def run_engine(model: str, overrides: dict, engine: dict) -> subprocess.CompletedProcess:
    name, revision = MODELS[model]
    job = {"model": name, "revision": revision, "overrides": overrides, "engine": engine, "requests": REQUESTS, "tokens": PROMPT_TOKENS,
           "memory": MEMORY}
    return subprocess.run([sys.executable, "-c", SCRIPT, json.dumps(job), str(EXAMPLE)], capture_output=True, text=True, timeout=1500)


@functools.cache
def answers(model: str, attention: str, eager: bool = False) -> tuple[list[str], list[str]]:
    """The pass keys and the answers. Fails if ROLM did not run all loops although it was asked for, or ran without being asked."""
    overrides = {"rolm": {}} if attention == "rolm" else {}
    done = run_engine(model, overrides, {"enforce_eager": True} if eager else {"compilation_config": DECODE_GRAPHS})
    assert done.returncode == 0, done.stderr[-3000:]
    result = json.loads(next(line for line in done.stdout.splitlines() if line.startswith("RESULT "))[len("RESULT "):])
    assert result["loops"] == (list(range(LOOPS)) if attention == "rolm" else [])
    return result["keys"], result["texts"]


@pytest.mark.parametrize("model", MODELS)
def test_exact_attention_finds_the_pass_key(model):
    keys, texts = answers(model, "exact")
    assert sum(key in text for key, text in zip(keys, texts)) >= REQUESTS - 1


@pytest.mark.parametrize("model", MODELS)
def test_rolm_finds_the_pass_key_and_mostly_agrees_with_exact_attention(model):
    keys, exact = answers(model, "exact")
    _, rolm = answers(model, "rolm")
    assert sum(key in text for key, text in zip(keys, rolm)) >= REQUESTS - 1
    assert sum(a == b for a, b in zip(exact, rolm)) >= REQUESTS * 2 // 3


def test_rolm_gives_the_same_answers_with_and_without_decode_graphs():
    assert answers("llama", "rolm", eager=True) == answers("llama", "rolm")


@pytest.mark.parametrize("engine, hint", [
    ({}, '"cudagraph_mode": "FULL_DECODE_ONLY"'),
    ({"compilation_config": DECODE_GRAPHS, "kv_cache_dtype": "fp8"}, 'kv_cache_dtype="auto"'),
    ({"compilation_config": DECODE_GRAPHS, "attention_config": {"backend": "TRITON_ATTN"}}, '"backend": "FLASH_ATTN"'),
    ({"compilation_config": DECODE_GRAPHS, "speculative_config": {"method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_max": 3}},
     "speculative_config=None"),
])
def test_wrong_engine_settings_raise_an_error_that_says_what_to_pass(engine, hint):
    done = run_engine("llama", {"rolm": {}}, engine)
    assert done.returncode != 0
    assert "ROLM needs these engine arguments" in done.stderr
    assert hint in done.stderr


def test_exact_attention_needs_no_engine_settings():
    done = run_engine("llama", {}, {})
    assert done.returncode == 0, done.stderr[-3000:]
