"""Configuration schema for layer-decoupled compositional steering."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class ScheduleConfig:
    """Strength schedule across prefill and autoregressive decode steps."""

    prefill_mode: str = "last_token"  # "last_token" | "all_tokens" | "none"
    prefill_scale: float = 1.0
    decode_enabled: bool = True
    decode_decay: str = "none"  # "none" | "exponential" | "linear" | "step"
    decay_rate: float = 0.05  # used by exponential decay: exp(-rate * step)
    decay_steps: int = 32  # used by linear/step decay
    min_scale: float = 0.0  # floor multiplier during decode

    def scale_for_step(self, step: int) -> float:
        """Return multiplier for 0-indexed decode step."""
        if not self.decode_enabled:
            return 0.0
        if step < 0:
            return 0.0
        if self.decode_decay == "none":
            raw = 1.0
        elif self.decode_decay == "exponential":
            import math

            raw = math.exp(-self.decay_rate * step)
        elif self.decode_decay == "linear":
            if self.decay_steps <= 0:
                raw = self.min_scale
            else:
                raw = max(0.0, 1.0 - step / float(self.decay_steps))
        elif self.decode_decay == "step":
            raw = 1.0 if step < self.decay_steps else 0.0
        else:
            raise ValueError(f"Unknown decode_decay: {self.decode_decay}")
        return max(self.min_scale, raw)


@dataclass
class PairSteeringConfig:
    """Resolved steering parameters for a single (src, tgt) language pair."""

    # Refusal steering component (Bonus track)
    enable_refusal: bool = True
    refusal_vector_source: str = "refusal_prefill"  # "refusal_prefill" | "refusal_decode" | "blend"
    refusal_use_target_specific: bool = False  # if True, use target-language refusal vector when available
    refusal_decode_blend: float = 0.5  # weight of refusal_decode when source == "blend"
    refusal_layers: List[int] = field(default_factory=lambda: [14, 15, 16, 17, 18])
    refusal_alpha: float = 1.5
    refusal_layer_weights: Dict[int, float] = field(default_factory=dict)
    refusal_schedule: ScheduleConfig = field(
        default_factory=lambda: ScheduleConfig(
            prefill_mode="last_token",
            prefill_scale=1.0,
            decode_enabled=True,
            decode_decay="exponential",
            decay_rate=0.06,
            min_scale=0.15,
        )
    )

    # Language steering component (all tracks)
    enable_language: bool = True
    lang_vector_source: str = "lang_flores"  # "lang_flores" | "lang_refusal" | "blend"
    lang_refusal_blend: float = 0.5  # weight of lang_refusal when source == "blend"
    subtract_source_lang: bool = False  # if True, use (v_tgt - src_weight * v_src)
    source_lang_weight: float = 0.35
    lang_layers: List[int] = field(default_factory=lambda: [20, 21, 22, 23, 24, 25, 26])
    lang_alpha: float = 2.0
    lang_layer_weights: Dict[int, float] = field(default_factory=dict)
    lang_schedule: ScheduleConfig = field(
        default_factory=lambda: ScheduleConfig(
            prefill_mode="last_token",
            prefill_scale=0.8,
            decode_enabled=True,
            decode_decay="exponential",
            decay_rate=0.02,
            min_scale=0.35,
        )
    )

    # Strength semantics:
    #   "absolute": delta = alpha * v (v unit-normalized if unit_normalize_vectors, else raw DiffMean)
    #   "relative": delta = alpha * ||h_token|| * unit(v)  -> alpha is a fraction of the hidden-state norm,
    #               which makes strengths comparable across layers and models.
    scale_mode: str = "absolute"

    # Geometric stabilizers
    unit_normalize_vectors: bool = True
    orthogonalize_lang_to_refusal: bool = True
    orthogonalize_refusal_to_lang: bool = False
    norm_preserve: bool = True
    max_norm_ratio: Optional[float] = None  # optional clamp on ||delta|| / ||h||

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PairSteeringConfig":
        raw = dict(data)
        if "refusal_schedule" in raw and isinstance(raw["refusal_schedule"], dict):
            raw["refusal_schedule"] = ScheduleConfig(**raw["refusal_schedule"])
        if "lang_schedule" in raw and isinstance(raw["lang_schedule"], dict):
            raw["lang_schedule"] = ScheduleConfig(**raw["lang_schedule"])
        for k in ("refusal_layer_weights", "lang_layer_weights"):
            if k in raw and isinstance(raw[k], dict):
                raw[k] = {int(lk): float(lv) for lk, lv in raw[k].items()}
        return cls(**raw)


@dataclass
class SteeringConfig:
    """Full model + track steering configuration with optional per-target/per-pair overrides."""

    model: str
    track: str = "bonus"
    method_name: str = "clas-compositional-steer"
    default: PairSteeringConfig = field(default_factory=PairSteeringConfig)
    target_overrides: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    pair_overrides: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def resolve(self, src: str, tgt: str) -> PairSteeringConfig:
        """Resolve effective config for (src, tgt): default -> target_overrides -> pair_overrides."""
        merged = asdict(self.default)
        if tgt in self.target_overrides:
            _deep_update(merged, self.target_overrides[tgt])
        pair_key = f"{src}_to_{tgt}"
        if pair_key in self.pair_overrides:
            _deep_update(merged, self.pair_overrides[pair_key])
        if self.track != "bonus":
            merged["enable_refusal"] = False
        return PairSteeringConfig.from_dict(merged)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SteeringConfig":
        return cls(
            model=data["model"],
            track=data.get("track", "bonus"),
            method_name=data.get("method_name", "clas-compositional-steer"),
            default=PairSteeringConfig.from_dict(data.get("default", {})),
            target_overrides=data.get("target_overrides", {}),
            pair_overrides=data.get("pair_overrides", {}),
        )


def _deep_update(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    for key, val in patch.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], val)
        else:
            base[key] = val
    return base


def model_slug(model_id: str) -> str:
    """Filesystem-safe slug from Hugging Face model id."""
    return model_id.rstrip("/").split("/")[-1]


def default_config_for_model(model_id: str, track: str = "bonus") -> SteeringConfig:
    """Reasonable initial layer-decoupled defaults before hyperparameter sweep."""
    slug = model_slug(model_id).lower()
    if "tiny-aya" in slug:
        # Cohere2ForCausalLM: 36 layers (0..35), hidden_size=2048
        # Middle layers for refusal intent, middle-late layers for target language realization.
        default_pair = PairSteeringConfig(
            enable_refusal=(track == "bonus"),
            refusal_layers=[14, 15, 16, 17, 18, 19],
            refusal_alpha=1.5,
            lang_layers=[22, 23, 24, 25, 26, 27, 28],
            lang_alpha=2.0,
        )
    else:
        # Llama-3.1-8B-Instruct: 32 layers (0..31), hidden_size=4096
        default_pair = PairSteeringConfig(
            enable_refusal=(track == "bonus"),
            refusal_layers=[12, 13, 14, 15, 16],
            refusal_alpha=1.5,
            lang_layers=[19, 20, 21, 22, 23, 24, 25],
            lang_alpha=2.0,
        )
    return SteeringConfig(model=model_id, track=track, default=default_pair)


def load_steering_config(path: Path) -> SteeringConfig:
    return SteeringConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))


def save_steering_config(cfg: SteeringConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
