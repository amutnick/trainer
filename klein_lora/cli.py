from __future__ import annotations

import argparse
import sys
from collections import Counter
from importlib import resources
from pathlib import Path

from .config import BASE_MODEL, DISTILLED_MODEL, ConfigError, load_config
from .data import BatchPlan, DatasetError, load_image, scan

MODELS = {"base": BASE_MODEL, "distilled": DISTILLED_MODEL}


def cmd_init(args) -> int:
    path = Path(args.path)
    if path.exists():
        raise ConfigError(f"{path} already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(resources.files(__package__).joinpath("template.yaml").read_text("utf-8"), "utf-8")
    print(f"Wrote {path}. Set name and datasets, then run: klein-lora check {path}")
    return 0


def cmd_check(args) -> int:
    cfg = load_config(args.config, args.set)
    found = scan(cfg)
    for kind, messages in (("error", found.errors), ("warning", found.warnings)):
        for m in messages:
            print(f"{kind}: {m}")
    if found.items:
        pairs = f" ({found.pairs} edit pairs)" if found.pairs else ""
        print(f"\n{found.images} images{pairs}, {len(found.items)} training items")
        for (w, h), n in sorted(Counter(i.size for i in found.items).items()):
            print(f"  {w:>5} x {h:<5} {n:>5}")
        per_epoch = BatchPlan(found.items, cfg.train.batch_size, cfg.train.seed).batches_per_epoch
        epochs = cfg.train.steps * cfg.train.grad_accum / per_epoch
        print(f"{cfg.train.steps} steps is about {epochs:.1f} epochs")
        print(f"\nExample caption: {found.items[0].caption}")
    print(f"\n{'Not ready' if found.errors else 'Ready to train'}: "
          f"{len(found.errors)} error(s), {len(found.warnings)} warning(s)")
    return 1 if found.errors else 0


def cmd_train(args) -> int:
    from .train import Trainer

    Trainer(load_config(args.config, args.set), resume=args.resume).run()
    return 0


def cmd_generate(args) -> int:
    import torch
    from diffusers import Flux2KleinPipeline

    from .model import pick_device

    for key in ("width", "height"):
        if getattr(args, key) is None:
            if not args.image:
                setattr(args, key, 1024)
        elif getattr(args, key) < 256 or getattr(args, key) % 16:
            raise ConfigError(f"--{key} must be at least 256 and a multiple of 16")
    if args.lora and not Path(args.lora).is_file():
        raise ConfigError(f"LoRA file not found: {args.lora}")
    for path in args.image:
        if not Path(path).is_file():
            raise ConfigError(f"image not found: {path}")
    images = [load_image(Path(p)) for p in args.image] or None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    pipe = Flux2KleinPipeline.from_pretrained(MODELS.get(args.model, args.model), dtype=dtype)
    distilled = args.model == "distilled" or pipe.config.is_distilled
    if args.lora:
        lora = Path(args.lora)
        pipe.load_lora_weights(str(lora.parent), weight_name=lora.name, adapter_name="lora")
        pipe.set_adapters("lora", args.scale)
    if device.type == "cuda" and not args.no_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    steps = args.steps or (4 if distilled else 50)
    guidance = args.guidance if args.guidance is not None else (1.0 if distilled else 4.0)
    for i in range(args.count):
        seed = args.seed + i
        image = pipe(prompt=args.prompt, image=images, width=args.width, height=args.height, num_inference_steps=steps,
                     guidance_scale=guidance, generator=torch.Generator().manual_seed(seed)).images[0]
        stem = Path(args.lora).stem if args.lora else "base"
        n = 0
        while (path := out / f"{stem}_seed{seed}_{n:02d}.png").exists():
            n += 1
        image.save(path)
        print(path)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="klein-lora", description="Train LoRAs for FLUX.2 [klein] Base 4B")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init", help="write a commented starter config")
    p.add_argument("path", nargs="?", default="config.yaml")
    p.set_defaults(func=cmd_init)

    for name, func, text in (("check", cmd_check, "validate the config and dataset without loading a model"),
                             ("train", cmd_train, "train a LoRA")):
        p = sub.add_parser(name, help=text)
        p.add_argument("config")
        p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                       help="override a setting, e.g. --set train.lr=5e-5 (repeatable)")
        p.set_defaults(func=func)
    p.add_argument("--resume", action="store_true", help="continue from the last save")

    p = sub.add_parser("generate", help="generate images, with or without a LoRA")
    p.add_argument("prompt")
    p.add_argument("--lora", help="path to a .safetensors LoRA")
    p.add_argument("--scale", type=float, default=1.0, help="LoRA strength")
    p.add_argument("--model", default="base", help="base, distilled (4 steps), a hub id or a local folder")
    p.add_argument("--image", action="append", default=[], metavar="PATH",
                   help="image to edit or refer to (repeatable)")
    p.add_argument("--width", type=int, help="default: 1024, or the size of the first --image")
    p.add_argument("--height", type=int, help="default: 1024, or the size of the first --image")
    p.add_argument("--steps", type=int, help="default: 50, or 4 for distilled")
    p.add_argument("--guidance", type=float, help="default: 4.0, or 1.0 for distilled")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--count", type=int, default=1, help="number of images; the seed goes up by one each time")
    p.add_argument("--out", default="output/generated")
    p.add_argument("--no-offload", action="store_true", help="keep everything on the GPU (faster, more VRAM)")
    p.set_defaults(func=cmd_generate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, DatasetError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
