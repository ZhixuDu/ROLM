"""Dory2.0 in the vLLM branch: answers with exact attention and with ROLM, and the errors for settings that ROLM does not support.

Every engine runs in a subprocess, so that a failed start cannot leave the test process without GPU memory. The tests skip
if the branch of vLLM that supports Dory2.0 or a GPU is missing.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import textwrap

import pytest

MODEL = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
MEMORY = 12 * 2**30  # bytes of the card that an engine may use


def _has_branch() -> bool:
    try:
        return importlib.util.find_spec("vllm.model_executor.models.dory2") is not None
    except ModuleNotFoundError:
        return False


def _has_gpu() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.engine,
    pytest.mark.skipif(not _has_branch(), reason="needs the vLLM branch that supports Dory2.0"),
    pytest.mark.skipif(not _has_gpu(), reason="needs a CUDA GPU"),
]

SCRIPT = textwrap.dedent(
    """
    import json, os, sys
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import torch
    from vllm import LLM, SamplingParams

    from rolm.reuse import Reuse

    attend, loops = Reuse.attend, set()

    def noted(self, layer, loop, *tensors):
        loops.add(loop)
        attend(self, layer, loop, *tensors)

    Reuse.attend = noted
    options, engine = json.loads(sys.argv[1]), json.loads(sys.argv[4])
    llm = LLM(
        model=sys.argv[2], trust_remote_code=True, dtype="bfloat16", max_model_len=8192, max_num_seqs=4, seed=0, hf_overrides=options,
        gpu_memory_utilization=int(sys.argv[3]) / torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory,
        compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}, **engine,
    )
    filler = "The grass is green. The sky is blue. The sun is bright. " * 150
    pass_key = filler + "The pass key is 71432. Remember it. 71432 is the pass key. " + filler
    prompts = [
        "What is the capital of France? Answer in one word.",
        "What is 17 plus 25? Answer with the number only.",
        pass_key + "\\nWhat is the pass key? Answer with the number only.",
    ]
    outputs = llm.chat([[{"role": "user", "content": p}] for p in prompts], SamplingParams(temperature=0.0, max_tokens=200))
    print("ANSWERS " + json.dumps([o.outputs[0].text for o in outputs]))
    print("PROMPT_TOKENS " + str(len(outputs[2].prompt_token_ids)))
    print("LOOPS " + json.dumps(sorted(loops)))
    """
)


def _run(options: dict, engine: dict | None = None) -> subprocess.CompletedProcess:
    command = [sys.executable, "-c", SCRIPT, json.dumps(options), MODEL, str(MEMORY), json.dumps(engine or {})]
    return subprocess.run(command, capture_output=True, text=True, timeout=900)


def _answers(options: dict) -> list[str]:
    done = _run(options)
    assert done.returncode == 0, done.stderr[-3000:]
    prompt_tokens = next(int(line.split()[1]) for line in done.stdout.splitlines() if line.startswith("PROMPT_TOKENS"))
    assert prompt_tokens > 3000
    loops = json.loads(next(line for line in done.stdout.splitlines() if line.startswith("LOOPS "))[len("LOOPS "):])
    assert loops == (list(range(options["n_recurrent_loops"])) if "rolm" in options else [])
    return json.loads(next(line for line in done.stdout.splitlines() if line.startswith("ANSWERS "))[len("ANSWERS "):])


LOOPS = {"n_recurrent_loops": 4, "recurrent_kv_cache_mode": "last_loop"}


@pytest.mark.parametrize("method", [{}, {"rolm": {}}], ids=["exact", "rolm"])
def test_answers(method: dict) -> None:
    capital, sum_, pass_key = _answers({**LOOPS, **method})
    assert "Paris" in capital
    assert "42" in sum_
    assert "71432" in pass_key


@pytest.mark.parametrize(
    "options, engine, hint",
    [
        ({"n_recurrent_loops": 4, "recurrent_kv_cache_mode": "per_loop", "rolm": {}}, {}, "recurrent_kv_cache_mode"),
        ({**LOOPS, "wise": {}}, {}, "Dory2.0 runs with exact attention or with ROLM"),
        (
            {**LOOPS, "rolm": {}},
            {"speculative_config": {"method": "loop_draft", "num_speculative_tokens": 3, "draft_loops": 1}},
            "speculative_config=None",
        ),
    ],
    ids=["per-loop cache", "baseline", "speculative decoding"],
)
def test_wrong_settings_raise_an_error_that_says_what_to_change(options: dict, engine: dict, hint: str) -> None:
    done = _run(options, engine)
    assert done.returncode != 0
    assert hint in done.stderr
