"""vLLM plug-in of ROLM. vLLM calls `plugin` in every process that it starts, so `vllm serve` finds the models without any code."""
from importlib.util import find_spec


def plugin() -> None:
    """Registers the looped models, and Dory2.0 if this vLLM has the branch for it.

    The models are registered by name. Importing them here would start CUDA in every process that uses vLLM, for any model."""
    from vllm import ModelRegistry

    ModelRegistry.register_model("RavenForCausalLM", "rolm.vllm.looped:RavenForCausalLM")
    if find_spec("vllm.model_executor.models.dory2") is not None:
        ModelRegistry.register_model("Dory2ForCausalLM", "rolm.vllm.dory2:Dory2ForCausalLM")
