"""Typed config with strict validation: a typo in a YAML key is an error, never silently ignored."""

from __future__ import annotations

import dataclasses
import math
import re
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path

import yaml

BASE_MODEL = "black-forest-labs/FLUX.2-klein-base-4B"
DISTILLED_MODEL = "black-forest-labs/FLUX.2-klein-4B"


class ConfigError(ValueError):
    pass


@dataclass
class DatasetConfig:
    path: str
    reference_path: str | None = None
    repeats: int = 1
    default_caption: str | None = None
    flip: bool = False
    weight: float = 1.0


@dataclass
class NetworkConfig:
    rank: int = 16
    alpha: float = 16.0
    dropout: float = 0.0
    targets: str | list[str] = "attention"


@dataclass
class TrainConfig:
    steps: int = 2000
    batch_size: int = 1
    grad_accum: int = 1
    lr: float = 1e-4
    optimizer: str = "adamw"
    weight_decay: float = 0.01
    lr_schedule: str = "constant"
    warmup_steps: int = 50
    max_grad_norm: float = 1.0
    caption_dropout: float = 0.05
    gradient_checkpointing: bool = True
    quantize: str = "none"
    dtype: str = "auto"
    seed: int = 42


@dataclass
class TimestepConfig:
    sampling: str = "logit_normal"
    mean: float = 0.0
    std: float = 1.0
    shift: float | str = "auto"


@dataclass
class SaveConfig:
    every: int = 250
    dtype: str = "fp16"
    tensorboard: bool = False


@dataclass
class SampleConfig:
    every: int = 250
    prompts: list[str] = field(default_factory=list)
    images: list[str] = field(default_factory=list)
    width: int = 1024
    height: int = 1024
    steps: int = 28
    guidance: float = 4.0
    seed: int = 42


@dataclass
class Config:
    name: str
    datasets: list[DatasetConfig]
    output_dir: str = "output"
    base_model: str = BASE_MODEL
    trigger: str | None = None
    resolution: list[int] = field(default_factory=lambda: [1024])
    max_aspect: float = 2.0
    network: NetworkConfig = field(default_factory=NetworkConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    timesteps: TimestepConfig = field(default_factory=TimestepConfig)
    save: SaveConfig = field(default_factory=SaveConfig)
    sample: SampleConfig = field(default_factory=SampleConfig)

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.name

    def validate(self) -> None:
        t, n, ts, s = self.train, self.network, self.timesteps, self.sample

        def need(ok: bool, message: str) -> None:
            if not ok:
                raise ConfigError(message)

        def choice(key: str, value, options: tuple) -> None:
            need(value in options, f"{key}: {value!r} is not one of {', '.join(options)}")

        need(bool(re.fullmatch(r"\w[\w.-]*", self.name)),
             f"name: {self.name!r} may only contain letters, digits, '_', '-' and '.', and not start with '.' or '-'")
        need(bool(self.datasets), "datasets: at least one entry is required")
        for i, d in enumerate(self.datasets):
            need(d.repeats >= 1, f"datasets[{i}].repeats must be at least 1")
            need(d.weight > 0, f"datasets[{i}].weight must be above 0")
        need(bool(self.resolution) and all(r >= 256 for r in self.resolution),
             "resolution: values must be at least 256")
        need(self.max_aspect >= 1, "max_aspect must be at least 1")
        need(n.rank >= 1, "network.rank must be at least 1")
        need(n.alpha > 0, "network.alpha must be above 0")
        need(0 <= n.dropout < 1, "network.dropout must be in [0, 1)")
        if isinstance(n.targets, str):
            choice("network.targets", n.targets, ("attention", "attention_text", "all"))
        need(bool(n.targets), "network.targets must not be empty")
        for key in ("steps", "batch_size", "grad_accum"):
            need(getattr(t, key) >= 1, f"train.{key} must be at least 1")
        need(t.lr > 0, "train.lr must be above 0")
        need(t.weight_decay >= 0, "train.weight_decay must not be negative")
        need(t.warmup_steps >= 0, "train.warmup_steps must not be negative")
        need(t.max_grad_norm > 0, "train.max_grad_norm must be above 0")
        need(0 <= t.caption_dropout <= 1, "train.caption_dropout must be in [0, 1]")
        choice("train.optimizer", t.optimizer, ("adamw", "adamw8bit", "prodigy"))
        choice("train.lr_schedule", t.lr_schedule, ("constant", "cosine", "linear"))
        choice("train.quantize", t.quantize, ("none", "int8", "nf4"))
        choice("train.dtype", t.dtype, ("auto", "bf16", "fp16", "fp32"))
        choice("timesteps.sampling", ts.sampling, ("logit_normal", "uniform"))
        need(ts.std > 0, "timesteps.std must be above 0")
        if isinstance(ts.shift, str):
            need(ts.shift == "auto", "timesteps.shift must be 'auto' or a number")
        else:
            need(ts.shift > 0, "timesteps.shift must be above 0")
        choice("save.dtype", self.save.dtype, ("fp16", "bf16", "fp32"))
        need(self.save.every >= 0 and s.every >= 0, "save.every and sample.every must not be negative")
        need(s.steps >= 1, "sample.steps must be at least 1")
        need(len(s.images) in (0, 1, len(s.prompts)),
             "sample.images: give one image for all prompts, or exactly one per prompt")
        for key in ("width", "height"):
            v = getattr(s, key)
            need(v >= 256 and v % 16 == 0, f"sample.{key} must be at least 256 and a multiple of 16")


def _coerce(value, hint, where: str):
    if dataclasses.is_dataclass(hint):
        return _build(hint, value, where)
    origin = typing.get_origin(hint)
    if origin in (types.UnionType, typing.Union):
        args = typing.get_args(hint)
        if value is None and type(None) in args:
            return None
        for arg in args:
            if arg is type(None):
                continue
            try:
                return _coerce(value, arg, where)
            except ConfigError:
                pass
    elif origin is list:
        if isinstance(value, list):
            (arg,) = typing.get_args(hint)
            return [_coerce(v, arg, f"{where}[{i}]") for i, v in enumerate(value)]
    elif hint is bool:
        if isinstance(value, bool):
            return value
    elif hint is float:
        # YAML 1.1 reads "1e-4" as a string, so strings are accepted when they parse.
        if isinstance(value, (int, float, str)) and not isinstance(value, bool):
            try:
                number = float(value)
            except ValueError:
                number = math.nan
            if math.isfinite(number):
                return number
    elif isinstance(value, hint) and not isinstance(value, bool):
        return value
    name = getattr(hint, "__name__", str(hint)) if origin is None else str(hint)
    raise ConfigError(f"{where}: expected {name}, got {value!r}")


def _build(cls, data, where: str):
    if not isinstance(data, dict):
        raise ConfigError(f"{where or 'config'}: expected a mapping, got {data!r}")
    prefix = f"{where}." if where else ""
    hints = typing.get_type_hints(cls)
    unknown = [str(k) for k in data if k not in hints]
    if unknown:
        raise ConfigError(f"unknown setting: {', '.join(prefix + k for k in unknown)}")
    for f in dataclasses.fields(cls):
        required = f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
        if required and f.name not in data:
            raise ConfigError(f"missing required setting: {prefix}{f.name}")
    return cls(**{k: _coerce(v, hints[k], prefix + k) for k, v in data.items()})


def load_config(path: str | Path, overrides: list[str] = ()) -> Config:
    """Read a YAML config and apply ``section.key=value`` overrides."""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ConfigError("the config file must contain a mapping")
        for item in overrides:
            key, sep, raw = item.partition("=")
            if not sep:
                raise ConfigError(f"--set {item!r}: expected key=value")
            *parents, leaf = key.split(".")
            node = data
            for p in parents:
                if not isinstance(node.get(p) or {}, dict):
                    raise ConfigError(f"--set {key}: {p!r} is not a section")
                node[p] = dict(node.get(p) or {})  # a copy, as YAML anchors can share one mapping
                node = node[p]
            node[leaf] = yaml.safe_load(raw)
    except OSError as e:
        raise ConfigError(f"cannot read config: {e}") from e
    except yaml.YAMLError as e:
        raise ConfigError(f"invalid YAML: {e}") from e
    cfg = _build(Config, data, "")
    cfg.validate()
    return cfg
