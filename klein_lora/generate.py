"""Generate images with the base or the distilled model, with or without a LoRA."""

from __future__ import annotations

from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline
from PIL import Image

from . import model
from .cache import free_memory


def generate(prompts: list[str], base: str, out: Path, images: list[Image.Image] | None = None,
             lora: Path | None = None, scale: float = 1.0, width: int | None = None, height: int | None = None,
             steps: int | None = None, guidance: float | None = None, seed: int = 42, count: int = 1,
             dtype: str = "auto", offload: bool = True, device: torch.device | None = None) -> list[Path]:
    """Write ``count`` images per prompt to ``out``. Steps and guidance default to what suits the model."""
    device = device or model.pick_device()
    if dtype == "auto" and device.type == "cpu":
        dtype = "fp32"
    helper = model.helper_dtype(dtype)
    out.mkdir(parents=True, exist_ok=True)

    # The text encoder and the transformer take 8 GB each, so they are loaded one after the other.
    text = model.load_text_pipeline(base, helper, device)
    distilled = text.config.is_distilled
    embeds = {prompt: model.encode_prompt(text, prompt) for prompt in {*prompts, ""}}
    del text
    free_memory()

    pipe = Flux2KleinPipeline(
        scheduler=model.load_scheduler(base), vae=model.load_vae(base, helper, device), text_encoder=None,
        tokenizer=None, transformer=model.open_transformer(base, model.training_dtype(dtype, device), device),
        is_distilled=distilled)
    if lora:
        pipe.load_lora_weights(str(lora.parent), weight_name=lora.name, adapter_name="lora")
        pipe.set_adapters("lora", scale)
    if device.type == "cuda" and offload:
        pipe.enable_model_cpu_offload()

    steps = steps or (4 if distilled else 50)
    guidance = guidance if guidance is not None else (1.0 if distilled else 4.0)
    stem, written = lora.stem if lora else "base", []
    for prompt in prompts:
        for s in range(seed, seed + count):
            with model.autocast(device, helper):  # for the VAE; the transformer applies its own
                image = pipe(prompt_embeds=embeds[prompt], negative_prompt_embeds=embeds[""], image=images, width=width,
                             height=height, num_inference_steps=steps, guidance_scale=guidance,
                             generator=torch.Generator().manual_seed(s)).images[0]
            n = 0
            while (path := out / f"{stem}_seed{s}_{n:02d}.png").exists():
                n += 1
            image.save(path)
            print(path, flush=True)
            written.append(path)
    return written
