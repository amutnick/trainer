"""FLUX.2 klein specifics: loading, latent and prompt encoding, the training loss, LoRA in and out."""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import torch
from diffusers import (
    AutoencoderKLFlux2,
    FlowMatchEulerDiscreteScheduler,
    Flux2KleinPipeline,
    Flux2Transformer2DModel,
)
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import save_file
from transformers import Qwen3ForCausalLM

from .config import Config, ConfigError, NetworkConfig, TimestepConfig

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}

# The single-stream blocks fuse Q, K, V and the MLP into one projection, so "attention" necessarily
# includes their MLP. The double-stream blocks keep separate image and text (add_*) projections.
_ATTENTION = [
    r"transformer_blocks\.\d+\.attn\.(to_q|to_k|to_v|to_out\.0)",
    r"single_transformer_blocks\.\d+\.attn\.(to_qkv_mlp_proj|to_out)",
]
_TEXT = [r"transformer_blocks\.\d+\.attn\.(add_q_proj|add_k_proj|add_v_proj|to_add_out)"]
_MLP = [r"transformer_blocks\.\d+\.(ff|ff_context)\.(linear_in|linear_out)"]
TARGET_PRESETS = {"attention": _ATTENTION, "attention_text": _ATTENTION + _TEXT, "all": _ATTENTION + _TEXT + _MLP}


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def training_dtype(name: str, device: torch.device) -> torch.dtype:
    """Resolve train.dtype. GPUs older than Ampere, such as the T4, only emulate bf16, which is far slower than fp16."""
    if name != "auto":
        return DTYPES[name]
    emulated = device.type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False)
    return torch.float16 if emulated else torch.bfloat16


def helper_dtype(name: str) -> torch.dtype:
    """For the text encoder and the preview VAE: never fp16, whose range is too small for them."""
    return torch.float32 if name == "fp32" else torch.bfloat16


def autocast(device: torch.device, dtype: torch.dtype) -> torch.autocast:
    return torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32)


# --- loading -----------------------------------------------------------------------------------------


def load_vae(base: str, dtype: torch.dtype, device: torch.device) -> AutoencoderKLFlux2:
    vae = AutoencoderKLFlux2.from_pretrained(base, subfolder="vae", dtype=dtype)
    return vae.to(device).eval().requires_grad_(False)


def load_text_pipeline(base: str, dtype: torch.dtype, device: torch.device) -> Flux2KleinPipeline:
    # Loaded straight onto the device: at 8 GB, a copy in system memory first would not fit on a free Colab machine.
    encoder = Qwen3ForCausalLM.from_pretrained(base, subfolder="text_encoder", dtype=dtype, device_map={"": device})
    encoder.eval().requires_grad_(False)
    return Flux2KleinPipeline.from_pretrained(
        base, text_encoder=encoder, vae=None, transformer=None, scheduler=None, dtype=dtype)


def load_transformer(cfg: Config, device: torch.device) -> Flux2Transformer2DModel:
    return open_transformer(cfg.base_model, training_dtype(cfg.train.dtype, device), device, cfg.train.quantize)


def open_transformer(base: str, dtype: torch.dtype, device: torch.device,
                     quantize: str = "none") -> Flux2Transformer2DModel:
    """The frozen transformer. It applies its own autocast, so callers need none."""
    kwargs = {}
    if quantize != "none":
        if device.type != "cuda":
            raise ConfigError(f"train.quantize: {quantize} needs a CUDA GPU")
        from diffusers import BitsAndBytesConfig

        kwargs["device_map"] = {"": device}
        kwargs["quantization_config"] = (
            BitsAndBytesConfig(load_in_8bit=True) if quantize == "int8" else
            BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
        )
    model = Flux2Transformer2DModel.from_pretrained(base, subfolder="transformer", dtype=dtype, **kwargs)
    if quantize == "none":
        model.to(device)
    if dtype == torch.float16:
        _widen_residual_stream(model, device)
        model.proj_out.register_forward_hook(lambda module, args, output: output.float())  # latents mix with bf16 ones
    model.forward = autocast(device, dtype)(model.forward)
    return model.requires_grad_(False)


def _widen_residual_stream(model: Flux2Transformer2DModel, device: torch.device) -> None:
    """Keep the sums that run through all blocks in fp32: some text tokens reach 87000, above fp16's limit of 65504.

    The blocks compute ``x = x + gate * output``. ``x`` starts out as the output of the two embedders. The gates come
    from the modulation layers and must be fp32 too, or the product overflows before it is added. The embedders also
    run in fp32, because the prompt embeddings contain values above 16000.
    """
    for layer in (model.x_embedder, model.context_embedder):
        layer.float()
        full_precision = torch.autocast(device.type, enabled=False)(layer.forward)
        layer.forward = lambda x, forward=full_precision: forward(x.float())
    for layer in (model.double_stream_modulation_img, model.double_stream_modulation_txt,
                  model.single_stream_modulation):
        layer.register_forward_hook(lambda module, args, output: output.float())


# --- encoding ----------------------------------------------------------------------------------------


@torch.no_grad()
def encode_pixels(vae: AutoencoderKLFlux2, pixels: torch.Tensor) -> torch.Tensor:
    """Pixels in [-1, 1] -> the normalised, patchified latents (B, 128, H/16, W/16) the transformer works on."""
    latents = Flux2KleinPipeline._patchify_latents(vae.encode(pixels).latent_dist.mode())
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(latents)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(latents)
    return (latents - mean) / std


@torch.no_grad()
def encode_prompt(pipe: Flux2KleinPipeline, prompt: str) -> torch.Tensor:
    # klein sees the 512-token padding (it takes no attention mask), so it must not be trimmed.
    return pipe.encode_prompt(prompt, device=pipe.text_encoder.device)[0]


# --- training objective ------------------------------------------------------------------------------


def auto_shift(image_tokens: int, scheduler_config) -> float:
    """The scheduler's resolution-dependent shift: larger images need more noise to lose their structure."""
    c = scheduler_config
    slope = (c.max_shift - c.base_shift) / (c.max_image_seq_len - c.base_image_seq_len)
    mu = c.base_shift + slope * (image_tokens - c.base_image_seq_len)
    return math.exp(min(max(mu, c.base_shift), c.max_shift))


def sample_sigmas(n: int, cfg: TimestepConfig, shift: float, generator: torch.Generator) -> torch.Tensor:
    """Noise levels in (0, 1); 1 is pure noise."""
    if cfg.sampling == "logit_normal":
        u = torch.sigmoid(cfg.mean + cfg.std * torch.randn(n, generator=generator))
    else:
        u = torch.rand(n, generator=generator)
    return shift * u / (1 + (shift - 1) * u)


def flow_loss(transformer, latents: torch.Tensor, prompt_embeds: torch.Tensor, noise: torch.Tensor,
              sigmas: torch.Tensor, reference: torch.Tensor | None = None) -> torch.Tensor:
    """Rectified-flow loss per sample: the model predicts the velocity ``noise - latents``.

    ``reference`` holds the clean latents of the "before" images of edit pairs. The model sees them as extra
    tokens with their own time coordinate; its output for those tokens is discarded, as when sampling.
    """
    s = sigmas.view(-1, 1, 1, 1)
    noisy = (1 - s) * latents + s * noise
    pack = Flux2KleinPipeline._pack_latents
    tokens, ids = pack(noisy), Flux2KleinPipeline._prepare_latent_ids(latents)
    n = tokens.shape[1]
    if reference is not None:
        reference_ids = Flux2KleinPipeline._prepare_image_ids([reference[:1]]).expand(len(reference), -1, -1)
        tokens, ids = torch.cat([tokens, pack(reference)], dim=1), torch.cat([ids, reference_ids], dim=1)
    # Everything goes in as fp32. The transformer casts the timestep to the dtype of hidden_states and then multiplies
    # it by 1000, so in half precision it would be off by up to 2 of the 1000 steps.
    prediction = transformer(
        hidden_states=tokens.float(),
        encoder_hidden_states=prompt_embeds.float(),
        timestep=sigmas.float(),
        img_ids=ids.to(latents.device),
        txt_ids=Flux2KleinPipeline._prepare_text_ids(prompt_embeds).to(latents.device),
        guidance=None,  # klein has no guidance embedding
        return_dict=False,
    )[0][:, :n]
    return (prediction.float() - pack(noise - latents).float()).pow(2).mean(dim=(1, 2))


# --- LoRA --------------------------------------------------------------------------------------------


def resolve_targets(model: torch.nn.Module, targets: str | list[str]) -> list[str]:
    patterns = TARGET_PRESETS[targets] if isinstance(targets, str) else targets
    linear = [name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)]
    found = set()
    for pattern in patterns:
        try:
            matched = [name for name in linear if re.fullmatch(pattern, name)]
        except re.error as e:
            raise ConfigError(f"network.targets: invalid regex {pattern!r}: {e}") from e
        if not matched:
            raise ConfigError(f"network.targets: {pattern!r} matches no linear layer")
        found.update(matched)
    return [name for name in linear if name in found]


def add_lora(model: Flux2Transformer2DModel, cfg: NetworkConfig) -> list[torch.nn.Parameter]:
    model.add_adapter(LoraConfig(
        r=cfg.rank, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout,
        init_lora_weights="gaussian", target_modules=resolve_targets(model, cfg.targets)))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()  # tiny updates vanish in half precision
    return params


def lora_state(model: Flux2Transformer2DModel) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}


def load_lora_state(model: Flux2Transformer2DModel, state: dict[str, torch.Tensor]) -> None:
    result = set_peft_model_state_dict(model, state)
    missing = [k for k in result.missing_keys if "lora_" in k]
    if result.unexpected_keys or missing:
        raise ConfigError("the saved LoRA does not match this network configuration")


def export_lora(model: Flux2Transformer2DModel, cfg: Config, path: Path, step: int) -> None:
    """Write a diffusers-format LoRA.

    alpha/rank is folded into the B matrices and the file declares alpha == rank, so it has the same
    strength in tools that ignore alpha metadata as in those that honour it.
    """
    dtype, scale = DTYPES[cfg.save.dtype], cfg.network.alpha / cfg.network.rank
    tensors = {}
    for key, value in lora_state(model).items():
        value = value * scale if ".lora_B." in key else value
        tensors[f"transformer.{key}"] = value.to(dtype).contiguous()
    adapter = {"transformer.r": cfg.network.rank, "transformer.lora_alpha": cfg.network.rank,
               "transformer.target_modules": resolve_exported_targets(tensors)}
    metadata = {"format": "pt", "lora_adapter_metadata": json.dumps(adapter), "base_model": cfg.base_model,
                "trigger": cfg.trigger or "", "step": str(step)}
    tmp = path.with_suffix(".tmp")
    save_file(tensors, tmp, metadata=metadata)
    os.replace(tmp, path)


def resolve_exported_targets(tensors: dict[str, torch.Tensor]) -> list[str]:
    suffix = ".lora_A.weight"
    return [k.removeprefix("transformer.").removesuffix(suffix) for k in tensors if k.endswith(suffix)]


def load_scheduler(base: str) -> FlowMatchEulerDiscreteScheduler:
    return FlowMatchEulerDiscreteScheduler.from_pretrained(base, subfolder="scheduler")
