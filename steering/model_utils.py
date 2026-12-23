"""Model loading, chat formatting, and architecture-agnostic layer discovery."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


def get_decoder_layers(model: Any):
    """Locate the transformer decoder layer ModuleList across supported HF architectures.

    Supports:
    - CohereLabs/tiny-aya-global (Cohere2ForCausalLM -> model.model.layers)
    - meta-llama/Llama-3.1-8B-Instruct (LlamaForCausalLM -> model.model.layers)
    - Qwen2/Qwen3/Mistral/Gemma2 (model.model.layers)
    - GPT-style fallbacks (transformer.h, gpt_neox.layers)
    """
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError(
        f"Cannot locate decoder layers on model type {type(model).__name__}. "
        "Expected model.model.layers, transformer.h, or gpt_neox.layers."
    )


def get_model_metadata(model: Any, model_id: str) -> Dict[str, Any]:
    """Extract architecture metadata useful for layer analysis and Cohere2 local/global inspection."""
    cfg = model.config
    layers = get_decoder_layers(model)
    meta: Dict[str, Any] = {
        "model_id": model_id,
        "architecture": type(model).__name__,
        "model_type": getattr(cfg, "model_type", "unknown"),
        "num_layers": len(layers),
        "hidden_size": int(getattr(cfg, "hidden_size", 0)),
        "vocab_size": int(getattr(cfg, "vocab_size", 0)),
    }
    # Cohere2 / Gemma2 models often expose layer_types or sliding_window_pattern
    layer_types = getattr(cfg, "layer_types", None)
    if layer_types is not None:
        meta["layer_types"] = list(layer_types)
    elif hasattr(cfg, "sliding_window_pattern") and cfg.sliding_window_pattern:
        pat = int(cfg.sliding_window_pattern)
        meta["layer_types"] = [
            "full_attention" if ((i + 1) % pat == 0) else "sliding_attention"
            for i in range(len(layers))
        ]
    return meta


def format_raw_chat_prompts(tokenizer: Any, questions: List[str]) -> List[str]:
    """Format raw questions under the OFFICIAL CLaS submission rules.

    Rules enforced:
    - Raw question as the ONLY user message (no language/refusal instruction added).
    - Model's default chat template and default system prompt.
    - add_generation_prompt=True.
    """
    prompts = []
    for q in questions:
        msgs = [{"role": "user", "content": q}]
        text = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
        )
        prompts.append(text)
    return prompts


def resolve_torch_dtype(dtype_name: str):
    """Map string dtype ('bfloat16', 'float16', 'auto') to torch dtype."""
    import torch

    name = (dtype_name or "bfloat16").lower()
    if name in ("bfloat16", "bf16"):
        return torch.bfloat16
    if name in ("float16", "fp16", "half"):
        return torch.float16
    if name == "auto":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    raise ValueError(f"Unsupported dtype: {dtype_name}")


def pretrained_dtype_kwargs(torch_dtype) -> Dict[str, Any]:
    """Use `dtype` on transformers>=4.56 / v5+, and `torch_dtype` on older v4.x releases."""
    import transformers
    from packaging.version import Version

    if Version(transformers.__version__) >= Version("4.56.0"):
        return {"dtype": torch_dtype}
    return {"torch_dtype": torch_dtype}


def load_model_and_tokenizer(
    model_id: str,
    device_map: str = "auto",
    attn_implementation: Optional[str] = None,
    dtype: str = "bfloat16",
) -> Tuple[Any, Any]:
    """Load HF causal LM (default official bfloat16; float16 allowed for T4 dev) with left-padding."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

    torch_dtype = resolve_torch_dtype(dtype)
    load_kwargs: Dict[str, Any] = {
        **pretrained_dtype_kwargs(torch_dtype),
        "device_map": device_map,
        "trust_remote_code": True,
    }
    if attn_implementation:
        load_kwargs["attn_implementation"] = attn_implementation

    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.eval()
    return model, tokenizer
