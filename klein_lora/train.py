from __future__ import annotations

import dataclasses
import json
import math
import os
import shutil
import signal
import time
from pathlib import Path

import torch
import yaml
from diffusers import Flux2KleinPipeline
from safetensors import safe_open
from tqdm import tqdm

from . import model
from .cache import Cache, free_memory
from .config import Config, ConfigError, TrainConfig
from .data import BatchPlan, fit_image, load_image, make_buckets, pick_bucket, require_items


def lr_factor(step: int, cfg: TrainConfig) -> float:
    """Multiplier for the 0-based step. A pure function of the step, so there is no state to resume."""
    if step < cfg.warmup_steps:
        return (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / (cfg.steps - cfg.warmup_steps)
    if cfg.lr_schedule == "cosine":
        return 0.5 * (1 + math.cos(math.pi * progress))
    return 1 - progress if cfg.lr_schedule == "linear" else 1.0


def make_optimizer(params: list[torch.nn.Parameter], cfg: TrainConfig) -> torch.optim.Optimizer:
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    extra = "quant" if cfg.optimizer == "adamw8bit" else "prodigy"
    try:
        if cfg.optimizer == "adamw8bit":
            from bitsandbytes.optim import AdamW8bit
            return AdamW8bit(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        from prodigyopt import Prodigy
        return Prodigy(params, lr=cfg.lr, weight_decay=cfg.weight_decay, decouple=True,
                       use_bias_correction=True, safeguard_warmup=True)
    except ImportError as e:
        raise ConfigError(f"{cfg.optimizer} is not installed: pip install -e '.[{extra}]'") from e


class StopFlag:
    """The first Ctrl-C (or SIGTERM) finishes the step and saves; a second one aborts."""

    def __init__(self):
        self.requested = False

    def _handle(self, signum, frame):
        if self.requested:
            raise KeyboardInterrupt
        self.requested = True
        tqdm.write("Stopping after this step and saving. Press Ctrl-C again to abort without saving.")

    def __enter__(self):
        self._old = {s: signal.signal(s, self._handle) for s in (signal.SIGINT, signal.SIGTERM)}
        return self

    def __exit__(self, *exc):
        for s, handler in self._old.items():
            signal.signal(s, handler)


def resume_fingerprint(cfg: Config) -> dict:
    """Settings that must not change when a run is resumed."""
    return {"base_model": cfg.base_model, "network": dataclasses.asdict(cfg.network),
            "optimizer": cfg.train.optimizer}


class Trainer:
    def __init__(self, cfg: Config, resume: bool = False, device: torch.device | None = None):
        self.cfg, self.resume = cfg, resume
        self.device = device or model.pick_device()
        self._cuda = self.device.type == "cuda"
        self.dtype = model.training_dtype(cfg.train.dtype, self.device)
        # fp16 gradients are scaled up so that small ones do not round to zero.
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.dtype == torch.float16)
        self.dir = cfg.run_dir
        self.state_path = self.dir / "resume.pt"
        if resume and not self.state_path.exists():
            raise ConfigError(f"nothing to resume: {self.state_path} does not exist")
        if not resume and self.dir.exists() and (self.state_path.exists() or any(self.dir.glob("*.safetensors"))):
            raise ConfigError(f"{self.dir} already holds a trained run: pass --resume, or choose another name")

    def run(self) -> Path:
        cfg, t = self.cfg, self.cfg.train
        found = require_items(cfg)
        self.sample_images = [load_image(Path(p).expanduser()) for p in self._checked_sample_images()]
        self.items = found.items
        for w in found.warnings:
            print(f"warning: {w}")
        if not self._cuda:
            print(f"warning: no CUDA GPU found, training on {self.device.type} will be very slow")

        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.yaml").write_text(yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False), "utf-8")
        self.cache = Cache(cfg)
        self.cache.build(self.items, self.device)
        self.plan = BatchPlan(self.items, t.batch_size, t.seed)
        self.scheduler = model.load_scheduler(cfg.base_model)
        self.transformer = model.load_transformer(cfg, self.device)
        torch.manual_seed(t.seed)  # the LoRA's random initialisation
        self.params = model.add_lora(self.transformer, cfg.network)
        if t.gradient_checkpointing:
            self.transformer.enable_gradient_checkpointing()
        self.optimizer = make_optimizer(self.params, t)
        start = self._load_state() if self.resume else 0
        if start >= t.steps:
            raise ConfigError(f"this run is already at step {start}; raise train.steps to continue it")

        pairs = f" ({found.pairs} edit pairs)" if found.pairs else ""
        print(f"{found.images} images{pairs}, {self.plan.batches_per_epoch} batches per epoch, "
              f"about {t.steps * t.grad_accum / self.plan.batches_per_epoch:.1f} epochs; "
              f"{sum(p.numel() for p in self.params) / 1e6:.1f}M trainable parameters; "
              f"training in {str(self.dtype).removeprefix('torch.')}")
        final = self.dir / f"{cfg.name}.safetensors"
        self._keep_finished(final)
        self._tensorboard = self._open_tensorboard()
        try:
            with StopFlag() as stop, self._open_metrics(start) as self._log:
                step = self._loop(start, stop)
        finally:
            if self._tensorboard:
                self._tensorboard.close()
        if step < t.steps:
            self._save(step)
            print(f"Stopped at step {step}. Continue with: klein-lora train {self.dir / 'config.yaml'} --resume")
            return self.lora_path(step)
        self._save_state(step)
        model.export_lora(self.transformer, cfg, final, step)
        print(f"Done: {final}")
        return final

    # --- the loop ---

    def _loop(self, start: int, stop: StopFlag) -> int:
        cfg, t = self.cfg, self.cfg.train
        if start == 0 and cfg.sample.every:
            self._sample(0)  # a baseline without the LoRA to compare against
        self.transformer.train()
        average = None
        with tqdm(total=t.steps, initial=start, desc="Training") as bar:
            for step in range(start, t.steps):
                began = time.perf_counter()
                for group in self.optimizer.param_groups:
                    group["lr"] = t.lr * lr_factor(step, t)
                loss, norm = self._gradients(step)
                if not (math.isfinite(loss) and math.isfinite(norm)):
                    advice = " or set train.dtype to bf16" if self.scaler.is_enabled() else ""
                    raise RuntimeError(f"loss became {loss} (gradient norm {norm}) at step {step + 1}. The last save "
                                       f"is intact; lower train.lr{advice} and resume from it with --resume.")
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

                done = step + 1
                average = loss if average is None else 0.98 * average + 0.02 * loss
                vram = {"vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)} if self._cuda else {}
                self._record(done, loss=loss, grad_norm=norm, lr=self.optimizer.param_groups[0]["lr"],
                             seconds=time.perf_counter() - began, **vram)
                bar.set_postfix(loss=f"{average:.4f}", **vram)
                bar.update()
                if stop.requested:
                    return done
                if cfg.save.every and done % cfg.save.every == 0 and done < t.steps:
                    self._save(done)
                if cfg.sample.every and (done % cfg.sample.every == 0 or done == t.steps):
                    self._sample(done)
        return t.steps

    def _gradients(self, step: int) -> tuple[float, float]:
        """Accumulate and clip the gradients of one step; returns the loss and the norm before clipping."""
        t = self.cfg.train
        while True:
            loss = sum(self._micro_step(step * t.grad_accum + i) for i in range(t.grad_accum))
            self.scaler.unscale_(self.optimizer)
            norm = torch.nn.utils.clip_grad_norm_(self.params, t.max_grad_norm).item()
            scale = self.scaler.get_scale()
            if math.isfinite(norm) or not math.isfinite(loss) or scale <= 1:
                return loss, norm
            # Only the scaled gradients overflowed. Redo the step rather than skip it, so that every step counts.
            self.scaler.update(scale / 2)
            self.optimizer.zero_grad(set_to_none=True)

    def _micro_step(self, n: int) -> float:
        """One forward and backward pass. All randomness comes from (seed, n), so resuming is exact."""
        cfg, t = self.cfg, self.cfg.train
        rng = torch.Generator().manual_seed((t.seed * 1_000_003 + n) % 2**63)
        torch.manual_seed((t.seed * 1_000_003 + n) % 2**63)  # LoRA dropout uses the global generator
        batch = [self.items[i] for i in self.plan[n]]
        latents = torch.stack([self.cache.latent(i) for i in batch])
        reference = None
        if batch[0].reference:  # the batch plan never mixes the two kinds
            reference = torch.stack([self.cache.latent(i.reference_item) for i in batch]).to(self.device)
        drop = torch.rand(len(batch), generator=rng) < t.caption_dropout
        prompts = torch.stack([self.cache.prompt("" if d else i.caption) for i, d in zip(batch, drop, strict=True)])
        noise = torch.randn(latents.shape, generator=rng)
        shift = cfg.timesteps.shift
        if shift == "auto":
            shift = model.auto_shift(latents.shape[2] * latents.shape[3], self.scheduler.config)
        sigmas = model.sample_sigmas(len(batch), cfg.timesteps, shift, rng)
        weights = torch.tensor([i.weight for i in batch])
        latents, prompts, noise, sigmas, weights = (
            x.to(self.device) for x in (latents, prompts, noise, sigmas, weights))
        losses = model.flow_loss(self.transformer, latents, prompts, noise, sigmas, reference)
        loss = (losses * weights).mean() / t.grad_accum
        self.scaler.scale(loss).backward()
        return loss.item()

    # --- output ---

    def lora_path(self, step: int) -> Path:
        return self.dir / f"{self.cfg.name}-step{step:06d}.safetensors"

    def _keep_finished(self, final: Path) -> None:
        """Continuing a finished run will overwrite its LoRA, so keep a copy under its step number."""
        if not final.exists():
            return
        with safe_open(final, "pt") as f:
            kept = self.lora_path(int(f.metadata()["step"]))
        if not kept.exists():
            tmp = kept.with_suffix(".tmp")
            shutil.copyfile(final, tmp)
            os.replace(tmp, kept)
            print(f"Kept the finished LoRA as {kept.name}")

    def _save(self, step: int) -> None:
        model.export_lora(self.transformer, self.cfg, self.lora_path(step), step)
        self._save_state(step)

    def _save_state(self, step: int) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        torch.save({"step": step, "fingerprint": resume_fingerprint(self.cfg),
                    "lora": model.lora_state(self.transformer), "optimizer": self.optimizer.state_dict(),
                    "scaler": self.scaler.state_dict()}, tmp)
        os.replace(tmp, self.state_path)

    def _load_state(self) -> int:
        state = torch.load(self.state_path, map_location="cpu", weights_only=True)
        if state["fingerprint"] != resume_fingerprint(self.cfg):
            raise ConfigError("base_model, network and train.optimizer cannot change when resuming; "
                              f"this run was started with {state['fingerprint']}")
        model.load_lora_state(self.transformer, state["lora"])
        self.optimizer.load_state_dict(state["optimizer"])
        if state.get("scaler"):  # empty unless the run was saved in fp16
            self.scaler.load_state_dict(state["scaler"])
        return state["step"]

    def _checked_sample_images(self) -> list[str]:
        for p in self.cfg.sample.images:
            if not Path(p).expanduser().is_file():
                raise ConfigError(f"sample.images: file not found: {p}")
        return self.cfg.sample.images

    def _preview_input(self, i: int) -> dict:
        """Size and reference image for preview i, with references prepared just like in training."""
        s = self.cfg.sample
        if not self.sample_images:
            return {"width": s.width, "height": s.height}
        image = self.sample_images[i if len(self.sample_images) > 1 else 0]
        size = pick_bucket(*image.size, make_buckets(int(math.sqrt(s.width * s.height)), self.cfg.max_aspect))
        return {"image": fit_image(image, size), "width": size[0], "height": size[1]}

    def _sample(self, step: int) -> None:
        cfg, s = self.cfg, self.cfg.sample
        prompts = self.cache.sample_prompts()
        if not prompts:
            return
        dtype = model.helper_dtype(cfg.train.dtype)
        vae = model.load_vae(cfg.base_model, dtype, self.device)
        pipe = Flux2KleinPipeline(scheduler=model.load_scheduler(cfg.base_model), vae=vae, text_encoder=None,
                                  tokenizer=None, transformer=self.transformer)
        pipe.set_progress_bar_config(desc=f"Preview at step {step}", leave=False)
        folder = self.dir / "samples"
        folder.mkdir(exist_ok=True)
        self.transformer.eval()
        try:
            for i, prompt in enumerate(prompts):
                with model.autocast(self.device, dtype):  # for the VAE; the transformer applies its own
                    image = pipe(
                        prompt_embeds=self.cache.prompt(prompt)[None].to(self.device, dtype),
                        negative_prompt_embeds=self.cache.prompt("")[None].to(self.device, dtype),
                        **self._preview_input(i), num_inference_steps=s.steps, guidance_scale=s.guidance,
                        generator=torch.Generator().manual_seed(s.seed),
                    ).images[0]
                image.save(folder / f"step{step:06d}_{i:02d}.png")
        finally:
            self.transformer.train()
            del pipe, vae
            free_memory()

    def _open_metrics(self, start: int):
        path = self.dir / "metrics.jsonl"
        lines = path.read_text("utf-8").splitlines(keepends=True) if path.exists() else []
        file = open(path, "w", encoding="utf-8")
        file.writelines(lines[:start])  # one line per step: drop any that are about to be redone
        return file

    def _open_tensorboard(self):
        if not self.cfg.save.tensorboard:
            return None
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as e:
            raise ConfigError("tensorboard is not installed: pip install -e '.[tensorboard]'") from e
        return SummaryWriter(self.dir / "tensorboard")

    def _record(self, step: int, **values: float) -> None:
        self._log.write(json.dumps({"step": step, **values}) + "\n")
        self._log.flush()
        if self._tensorboard:
            for k, v in values.items():
                self._tensorboard.add_scalar(k, v, step)
