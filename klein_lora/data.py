"""Dataset scanning, aspect-ratio buckets and batching. Has no torch dependency, so `check` is instant."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageOps

from .config import Config

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
BUCKET_STEP = 64  # pixels; must stay a multiple of 16 (8x VAE downsampling times 2x2 patches)


class DatasetError(ValueError):
    pass


@dataclass(frozen=True)
class Item:
    path: Path
    caption: str
    size: tuple[int, int]  # training width, height
    flip: bool = False
    weight: float = 1.0
    repeats: int = 1


@dataclass
class Scan:
    items: list[Item] = field(default_factory=list)
    images: int = 0
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def make_buckets(resolution: int, max_aspect: float) -> list[tuple[int, int]]:
    """All (w, h) sizes with about resolution**2 pixels, never more, up to max_aspect elongation."""
    area = resolution * resolution
    buckets = set()
    side = resolution // BUCKET_STEP * BUCKET_STEP
    buckets.add((side, side))
    w = BUCKET_STEP
    while w <= resolution * math.sqrt(max_aspect) + BUCKET_STEP:
        h = area // w // BUCKET_STEP * BUCKET_STEP
        if h and max(w / h, h / w) <= max_aspect:
            buckets |= {(w, h), (h, w)}
        w += BUCKET_STEP
    return sorted(buckets)


def pick_bucket(width: int, height: int, buckets: list[tuple[int, int]]) -> tuple[int, int]:
    """Closest aspect ratio; ties go to the larger bucket."""
    target = math.log(width / height)
    return min(buckets, key=lambda b: (round(abs(math.log(b[0] / b[1]) - target), 6), -b[0] * b[1], b))


def apply_trigger(text: str, trigger: str | None, prepend: bool = True) -> str:
    if not trigger:
        return text
    if "[trigger]" in text:
        return text.replace("[trigger]", trigger)
    if prepend and trigger not in text:
        return f"{trigger}, {text}" if text else trigger
    return text


def load_image(path: Path) -> Image.Image:
    """Open upright and as RGB, with transparency flattened onto white."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
            im = im.convert("RGBA")
            background = Image.new("RGBA", im.size, "white")
            im = Image.alpha_composite(background, im)
        return im.convert("RGB")


def fit_image(im: Image.Image, size: tuple[int, int], flip: bool = False) -> Image.Image:
    """Scale to cover the bucket, then centre-crop."""
    im = ImageOps.fit(im, size, Image.Resampling.LANCZOS)
    return ImageOps.mirror(im) if flip else im


def scan(cfg: Config) -> Scan:
    result = Scan()
    resolutions = sorted(set(cfg.resolution))
    buckets = {r: make_buckets(r, cfg.max_aspect) for r in resolutions}
    for ds in cfg.datasets:
        root = Path(ds.path).expanduser()
        if not root.is_dir():
            result.errors.append(f"dataset folder not found: {root}")
            continue
        paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
                       and not any(part.startswith(".") for part in p.relative_to(root).parts))
        if not paths:
            result.errors.append(f"no images in {root} (looked for {', '.join(sorted(IMAGE_SUFFIXES))})")
        captioned = Counter(p.with_suffix("") for p in paths)
        for stem, count in captioned.items():
            if count > 1:
                result.warnings.append(f"{count} images share the caption file {stem}.txt")
        for path in paths:
            try:
                width, height = load_image(path).size  # a full decode, so truncated files are caught here
            except Exception as e:
                result.errors.append(f"cannot read {path}: {e}")
                continue
            sidecar = path.with_suffix(".txt")
            try:
                caption = sidecar.read_text(encoding="utf-8-sig") if sidecar.is_file() else ds.default_caption
            except UnicodeDecodeError:
                result.errors.append(f"caption is not UTF-8: {sidecar}")
                continue
            caption = apply_trigger(" ".join((caption or "").split()), cfg.trigger)
            if not caption:
                result.errors.append(f"no caption for {path} (add a .txt, default_caption or trigger)")
                continue
            if "[trigger]" in caption:
                result.errors.append(f"caption for {path} uses [trigger] but no trigger is set")
                continue
            result.images += 1
            aspect = max(width / height, height / width)
            if aspect > cfg.max_aspect * 1.1:
                result.warnings.append(f"{path} is {aspect:.1f}:1 and will be cropped (max_aspect {cfg.max_aspect:g})")
            for i, res in enumerate(resolutions):
                size = pick_bucket(width, height, buckets[res])
                scale = max(size[0] / width, size[1] / height)
                if scale > 1.1:
                    if i > 0:
                        continue  # too small for this size, but already covered by a lower one
                    result.warnings.append(f"{path} is {width}x{height} and will be upscaled {scale:.1f}x")
                for flip in (False, True) if ds.flip else (False,):
                    result.items.append(Item(path, caption, size, flip, ds.weight, ds.repeats))
    return result


def require_items(cfg: Config) -> Scan:
    result = scan(cfg)
    if result.errors:
        shown = "\n  ".join(result.errors[:20])
        more = f"\n  ... and {len(result.errors) - 20} more" if len(result.errors) > 20 else ""
        raise DatasetError(f"{len(result.errors)} dataset problem(s):\n  {shown}{more}")
    return result


class BatchPlan:
    """Random-access batch schedule.

    ``plan[n]`` depends only on the seed and n, so resuming a run at any step reproduces the
    exact order without saving any sampler state. All items in a batch share one size.
    """

    def __init__(self, items: list[Item], batch_size: int, seed: int):
        self.batch_size, self.seed = batch_size, seed
        self.groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        for i, item in enumerate(items):
            self.groups[item.size] += [i] * item.repeats
        self.batches_per_epoch = sum(math.ceil(len(g) / batch_size) for g in self.groups.values())
        if not self.batches_per_epoch:
            raise DatasetError("the dataset is empty")
        self._epoch: tuple[int, list[list[int]]] | None = None

    def __getitem__(self, n: int) -> list[int]:
        epoch, offset = divmod(n, self.batches_per_epoch)
        if self._epoch is None or self._epoch[0] != epoch:
            rng = random.Random(f"{self.seed}/{epoch}")
            batches = []
            for size in sorted(self.groups):
                group = self.groups[size].copy()
                rng.shuffle(group)
                batches += [group[i:i + self.batch_size] for i in range(0, len(group), self.batch_size)]
            rng.shuffle(batches)
            self._epoch = epoch, batches
        return self._epoch[1][offset]
