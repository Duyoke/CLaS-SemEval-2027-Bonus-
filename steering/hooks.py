"""PyTorch forward hooks for layer-decoupled, orthogonal, norm-preserving steering.

Design goals:
- Works seamlessly on both Cohere2ForCausalLM (tiny-aya-global) and LlamaForCausalLM (Llama-3.1-8B-Instruct),
  safely handling decoder layers that return either a Tensor or a tuple (hidden_states, ...).
- Decouples Refusal steering (middle layers) from Language steering (middle-late layers) with
  independent prefill/decode schedules and optional orthogonalization + norm preservation.
- Zero prompt modification, zero decoding hacks, zero post-processing.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np

from steering.config import PairSteeringConfig
from steering.model_utils import get_decoder_layers


def orthogonalize_np(vec: np.ndarray, against: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Remove component of `vec` parallel to `against`."""
    denom = float(np.dot(against, against))
    if denom < eps:
        return vec.copy()
    proj = (float(np.dot(vec, against)) / denom) * against
    return vec - proj


def normalize_np(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < eps:
        return vec.copy()
    return vec / norm


def apply_delta_np(
    hidden: np.ndarray,
    delta: np.ndarray,
    norm_preserve: bool = True,
    max_norm_ratio: Optional[float] = None,
    relative: bool = False,
    eps: float = 1e-8,
) -> np.ndarray:
    """Reference numpy implementation of vector update for CPU verification and tests.

    If `relative`, `delta` is interpreted as (alpha * unit_vector) and scaled by each token's ||h||.
    """
    h = hidden.astype(np.float32, copy=False)
    d = delta.astype(np.float32, copy=False)
    orig_norm = np.linalg.norm(h, axis=-1, keepdims=True)
    if relative:
        d = d * orig_norm
    if max_norm_ratio is not None and max_norm_ratio > 0:
        d_norm = np.linalg.norm(d, axis=-1, keepdims=True)
        max_d = max_norm_ratio * orig_norm
        scale = np.minimum(1.0, max_d / (d_norm + eps))
        d = d * scale
    steered = h + d
    if norm_preserve:
        new_norm = np.linalg.norm(steered, axis=-1, keepdims=True)
        steered = steered * (orig_norm / (new_norm + eps))
    return steered.astype(hidden.dtype, copy=False)


class VectorBank:
    """In-memory store of precomputed per-layer steering directions for one model."""

    def __init__(
        self,
        lang_flores: Optional[Dict[str, Any]] = None,
        lang_refusal: Optional[Dict[str, Any]] = None,
        refusal_prefill: Optional[Dict[str, Any]] = None,
        refusal_decode: Optional[Dict[str, Any]] = None,
    ):
        # Each dict maps key -> tensor/array of shape [num_layers, hidden_dim]
        # refusal_* dicts contain key "global" and optionally per-language codes ("en", "ar", ...)
        self.lang_flores = lang_flores or {}
        self.lang_refusal = lang_refusal or {}
        self.refusal_prefill = refusal_prefill or {}
        self.refusal_decode = refusal_decode or {}

    @classmethod
    def load(cls, artifact_dir) -> "VectorBank":
        """Load saved .pt vector banks from `artifact_dir`."""
        from pathlib import Path
        import torch

        d = Path(artifact_dir)

        def _maybe_load(name: str) -> Dict[str, Any]:
            p = d / name
            if not p.exists():
                return {}
            return torch.load(p, map_location="cpu", weights_only=True)

        return cls(
            lang_flores=_maybe_load("lang_flores.pt"),
            lang_refusal=_maybe_load("lang_refusal.pt"),
            refusal_prefill=_maybe_load("refusal_prefill.pt"),
            refusal_decode=_maybe_load("refusal_decode.pt"),
        )

    def get_refusal_vector(self, cfg: PairSteeringConfig, tgt: str, layer: int):
        """Return refusal direction [hidden_dim] at `layer` according to `cfg`."""
        key = tgt if cfg.refusal_use_target_specific else "global"

        def _pick(store: Dict[str, Any]):
            if key in store:
                return store[key][layer]
            if "global" in store:
                return store["global"][layer]
            return None

        src = cfg.refusal_vector_source
        if src == "refusal_prefill":
            return _pick(self.refusal_prefill)
        if src == "refusal_decode":
            return _pick(self.refusal_decode)
        if src == "blend":
            v_pre = _pick(self.refusal_prefill)
            v_dec = _pick(self.refusal_decode)
            if v_pre is None:
                return v_dec
            if v_dec is None:
                return v_pre
            w = float(cfg.refusal_decode_blend)
            blended = (1.0 - w) * _unit_tensor(v_pre) + w * _unit_tensor(v_dec)
            if not cfg.unit_normalize_vectors and cfg.scale_mode == "absolute":
                target_norm = (1.0 - w) * float(v_pre.float().norm()) + w * float(v_dec.float().norm())
                return _unit_tensor(blended) * target_norm
            return blended
        raise ValueError(f"Unknown refusal_vector_source: {src}")

    def get_lang_vector(self, cfg: PairSteeringConfig, src: str, tgt: str, layer: int):
        """Return language direction [hidden_dim] at `layer` according to `cfg`."""

        def _for_lang(code: str):
            mode = cfg.lang_vector_source
            if mode == "lang_flores":
                return self.lang_flores.get(code)[layer] if code in self.lang_flores else None
            if mode == "lang_refusal":
                return self.lang_refusal.get(code)[layer] if code in self.lang_refusal else None
            if mode == "blend":
                v_f = self.lang_flores.get(code)[layer] if code in self.lang_flores else None
                v_r = self.lang_refusal.get(code)[layer] if code in self.lang_refusal else None
                if v_f is None:
                    return v_r
                if v_r is None:
                    return v_f
                w = float(cfg.lang_refusal_blend)
                blended = (1.0 - w) * _unit_tensor(v_f) + w * _unit_tensor(v_r)
                if not cfg.unit_normalize_vectors and cfg.scale_mode == "absolute":
                    target_norm = (1.0 - w) * float(v_f.float().norm()) + w * float(v_r.float().norm())
                    return _unit_tensor(blended) * target_norm
                return blended
            raise ValueError(f"Unknown lang_vector_source: {mode}")

        v_tgt = _for_lang(tgt)
        if v_tgt is None:
            return None
        if cfg.subtract_source_lang and src != tgt:
            v_src = _for_lang(src)
            if v_src is not None:
                if not cfg.unit_normalize_vectors and cfg.scale_mode == "absolute":
                    v_tgt = v_tgt.float() - float(cfg.source_lang_weight) * v_src.float()
                else:
                    v_tgt = _unit_tensor(v_tgt) - float(cfg.source_lang_weight) * _unit_tensor(v_src)
        return v_tgt


def _unit_tensor(t, eps: float = 1e-8):
    t_f = t.float()
    return t_f / (t_f.norm() + eps)


def _orthogonalize_tensor(vec, against, eps: float = 1e-8):
    v = vec.float()
    a = against.float()
    denom = (a * a).sum()
    if float(denom) < eps:
        return v
    return v - ((v * a).sum() / denom) * a


class CompositionalSteeringController:
    """Manages PyTorch forward hooks on decoder layers for compositional steering."""

    def __init__(self, model: Any, bank: VectorBank):
        self.model = model
        self.layers = get_decoder_layers(model)
        self.bank = bank

        self._handles = []
        self._first_layer: Optional[int] = None
        self._has_prefilled: bool = False
        self._current_is_prefill: bool = True
        self._decode_step: int = -1

    def reset(self) -> None:
        """Reset per-batch step tracking before each `model.generate(...)` call."""
        self._has_prefilled = False
        self._current_is_prefill = True
        self._decode_step = -1

    def _prepare_layer_vectors(
        self, cfg: PairSteeringConfig, src: str, tgt: str
    ) -> Dict[int, Tuple[Optional[Any], Optional[Any]]]:
        """Precompute (v_refusal, v_lang) unit/orthogonalized float32 vectors per hooked layer."""
        import torch

        ref_layers = set(cfg.refusal_layers) if cfg.enable_refusal else set()
        lang_layers = set(cfg.lang_layers) if cfg.enable_language else set()
        all_layers = sorted(ref_layers | lang_layers)

        prepared: Dict[int, Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = {}
        for l_idx in all_layers:
            v_ref = self.bank.get_refusal_vector(cfg, tgt, l_idx) if l_idx in ref_layers else None
            v_lang = self.bank.get_lang_vector(cfg, src, tgt, l_idx) if l_idx in lang_layers else None

            if v_ref is not None:
                v_ref = v_ref.float()
            if v_lang is not None:
                v_lang = v_lang.float()

            # Orthogonalize on shared layers (or against the layer's counterpart vector if available)
            if v_lang is not None and cfg.orthogonalize_lang_to_refusal:
                ref_basis = v_ref if v_ref is not None else self.bank.get_refusal_vector(cfg, tgt, l_idx)
                if ref_basis is not None:
                    v_lang = _orthogonalize_tensor(v_lang, ref_basis)

            if v_ref is not None and cfg.orthogonalize_refusal_to_lang:
                lang_basis = v_lang if v_lang is not None else self.bank.get_lang_vector(cfg, src, tgt, l_idx)
                if lang_basis is not None:
                    v_ref = _orthogonalize_tensor(v_ref, lang_basis)

            if cfg.unit_normalize_vectors or cfg.scale_mode == "relative":
                if v_ref is not None:
                    v_ref = _unit_tensor(v_ref)
                if v_lang is not None:
                    v_lang = _unit_tensor(v_lang)

            # Apply per-layer static weights and global alphas
            if v_ref is not None:
                w_ref = float(cfg.refusal_layer_weights.get(l_idx, 1.0)) * float(cfg.refusal_alpha)
                v_ref = v_ref * w_ref
            if v_lang is not None:
                w_lang = float(cfg.lang_layer_weights.get(l_idx, 1.0)) * float(cfg.lang_alpha)
                v_lang = v_lang * w_lang

            prepared[l_idx] = (v_ref, v_lang)
        return prepared

    def _make_hook(self, layer_idx: int, v_ref, v_lang, cfg: PairSteeringConfig):
        import torch

        device_cache: Dict[Tuple[Any, Any], Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = {}

        def _get_on_device(device, dtype):
            key = (device, dtype)
            if key not in device_cache:
                vr = v_ref.to(device=device, dtype=torch.float32) if v_ref is not None else None
                vl = v_lang.to(device=device, dtype=torch.float32) if v_lang is not None else None
                device_cache[key] = (vr, vl)
            return device_cache[key]

        relative = cfg.scale_mode == "relative"
        need_norm = bool(cfg.norm_preserve or cfg.max_norm_ratio or relative)

        def hook_fn(_module, _inputs, output):
            # Advance step state once per forward pass (at the earliest hooked layer)
            if layer_idx == self._first_layer:
                if not self._has_prefilled:
                    self._current_is_prefill = True
                    self._has_prefilled = True
                else:
                    self._current_is_prefill = False
                    self._decode_step += 1

            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
                return output

            vr, vl = _get_on_device(hidden.device, hidden.dtype)

            # Determine active delta and token positions for this forward pass
            if self._current_is_prefill:
                ref_active = vr is not None and cfg.refusal_schedule.prefill_mode != "none"
                lang_active = vl is not None and cfg.lang_schedule.prefill_mode != "none"
                if not ref_active and not lang_active:
                    return output

                h_f = hidden.float()
                orig_norm = h_f.norm(dim=-1, keepdim=True) if need_norm else None
                delta = torch.zeros_like(h_f)

                if ref_active:
                    d_ref = vr * float(cfg.refusal_schedule.prefill_scale)
                    if cfg.refusal_schedule.prefill_mode == "last_token":
                        delta[:, -1:, :] = delta[:, -1:, :] + d_ref
                    elif cfg.refusal_schedule.prefill_mode == "all_tokens":
                        delta = delta + d_ref
                    else:
                        raise ValueError(f"Unknown prefill_mode: {cfg.refusal_schedule.prefill_mode}")

                if lang_active:
                    d_lang = vl * float(cfg.lang_schedule.prefill_scale)
                    if cfg.lang_schedule.prefill_mode == "last_token":
                        delta[:, -1:, :] = delta[:, -1:, :] + d_lang
                    elif cfg.lang_schedule.prefill_mode == "all_tokens":
                        delta = delta + d_lang
                    else:
                        raise ValueError(f"Unknown prefill_mode: {cfg.lang_schedule.prefill_mode}")
            else:
                step = self._decode_step
                ref_scale = cfg.refusal_schedule.scale_for_step(step) if vr is not None else 0.0
                lang_scale = cfg.lang_schedule.scale_for_step(step) if vl is not None else 0.0
                if ref_scale == 0.0 and lang_scale == 0.0:
                    return output

                h_f = hidden.float()
                orig_norm = h_f.norm(dim=-1, keepdim=True) if need_norm else None
                delta_1d = None
                if ref_scale != 0.0:
                    delta_1d = vr * ref_scale
                if lang_scale != 0.0:
                    term = vl * lang_scale
                    delta_1d = term if delta_1d is None else (delta_1d + term)
                delta = delta_1d.view(1, 1, -1)

            if relative:
                # alpha is a fraction of each token's hidden-state norm
                delta = delta * orig_norm

            if cfg.max_norm_ratio is not None and cfg.max_norm_ratio > 0:
                d_norm = delta.norm(dim=-1, keepdim=True)
                max_d = float(cfg.max_norm_ratio) * orig_norm
                clamp_scale = torch.clamp(max_d / (d_norm + 1e-8), max=1.0)
                delta = delta * clamp_scale

            steered = h_f + delta
            if cfg.norm_preserve:
                new_norm = steered.norm(dim=-1, keepdim=True)
                steered = steered * (orig_norm / (new_norm + 1e-8))

            steered = steered.to(dtype=hidden.dtype)
            if is_tuple:
                return (steered,) + output[1:]
            return steered

        return hook_fn

    def attach(self, cfg: PairSteeringConfig, src: str, tgt: str) -> None:
        self.detach()
        prepared = self._prepare_layer_vectors(cfg, src, tgt)
        if not prepared:
            return
        self._first_layer = min(prepared.keys())
        self.reset()
        for l_idx, (v_ref, v_lang) in prepared.items():
            handle = self.layers[l_idx].register_forward_hook(
                self._make_hook(l_idx, v_ref, v_lang, cfg)
            )
            self._handles.append(handle)

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._first_layer = None

    @contextmanager
    def active(self, cfg: PairSteeringConfig, src: str, tgt: str) -> Iterable["CompositionalSteeringController"]:
        self.attach(cfg, src, tgt)
        try:
            yield self
        finally:
            self.detach()
