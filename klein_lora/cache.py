"""On-disk cache of latents and prompt embeddings.

The text encoder is larger than the transformer. Encoding everything first means that the two are
never in memory together, and repeat runs on the same data skip encoding entirely.
"""

from __future__ import annotations

import gc
import hashlib
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load, save_file
from tqdm import tqdm

from . import model
from .config import Config
from .data import Item, apply_trigger, fit_image, load_image

VERSION = "1"  # bump when the encoding changes, to invalidate old files
RETRY_WAITS = (1, 5, 15, 30, 60)  # seconds


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _digest(*parts) -> str:
    return hashlib.sha256("\0".join(str(p) for p in (VERSION, *parts)).encode()).hexdigest()[:32]


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> torch.Tensor:
    """Read a cached tensor. Network drives, such as Google Drive in Colab, can lose sight of a file for a moment."""
    for wait in RETRY_WAITS:
        try:
            return load(path.read_bytes())["x"]
        except OSError as e:
            tqdm.write(f"Cannot read {path.name} ({type(e).__name__}); trying again in {wait} s")
            time.sleep(wait)
    return load(path.read_bytes())["x"]


class Cache:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.root = Path(cfg.output_dir) / ".cache"
        self.prompt = lru_cache(maxsize=32)(self._load_prompt)  # about 8 MB each
        self._latent = lru_cache(maxsize=512)(_read)  # about 1 MB each at 768 px; saves rereading them every epoch
        self._hash = lru_cache(maxsize=None)(_file_hash)  # per run, so the next one notices edited images

    def latent_path(self, item: Item) -> Path:
        key = _digest(self.cfg.base_model, self._hash(item.path), item.size, item.flip)
        return self.root / "latents" / f"{key}.safetensors"

    def prompt_path(self, prompt: str) -> Path:
        return self.root / "prompts" / f"{_digest(self.cfg.base_model, prompt)}.safetensors"

    @staticmethod
    def _write(path: Path, tensor: torch.Tensor) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")  # a killed run must not leave a half-written entry
        save_file({"x": tensor.cpu().contiguous()}, tmp)
        os.replace(tmp, path)

    def latent(self, item: Item) -> torch.Tensor:
        return self._latent(self.latent_path(item))

    def _load_prompt(self, prompt: str) -> torch.Tensor:
        return _read(self.prompt_path(prompt))

    def sample_prompts(self) -> list[str]:
        return [apply_trigger(p, self.cfg.trigger, prepend=False) for p in self.cfg.sample.prompts]

    def build(self, items: list[Item], device: torch.device) -> None:
        pictures = [*items, *(i.reference_item for i in items if i.reference)]
        todo = {self.latent_path(i): i for i in tqdm(pictures, desc="Checking cache", leave=False)}
        todo = {p: i for p, i in todo.items() if not p.exists()}
        if todo:
            # Full precision: nothing else is loaded, and encoding errors would be baked in for the whole run.
            vae = model.load_vae(self.cfg.base_model, torch.float32, device)
            for path, item in tqdm(todo.items(), desc="Encoding images"):
                image = fit_image(load_image(item.path), item.size, item.flip)
                pixels = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)[None]
                latent = model.encode_pixels(vae, pixels.to(device, torch.float32) / 127.5 - 1)[0]
                if not latent.isfinite().all():
                    raise RuntimeError(f"the VAE produced invalid values for {item.path}")
                self._write(path, latent)
            del vae
            free_memory()

        prompts = {"", *(i.caption for i in items), *self.sample_prompts()}
        prompts = [p for p in sorted(prompts) if not self.prompt_path(p).exists()]
        if prompts:
            pipe = model.load_text_pipeline(self.cfg.base_model, model.helper_dtype(self.cfg.train.dtype), device)
            for prompt in tqdm(prompts, desc="Encoding captions"):
                self._write(self.prompt_path(prompt), model.encode_prompt(pipe, prompt)[0])
            del pipe
            free_memory()
