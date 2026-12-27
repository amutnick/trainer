from collections import Counter
from pathlib import Path

import pytest
from PIL import Image

from klein_lora.config import load_config
from klein_lora.data import (
    BatchPlan,
    DatasetError,
    Item,
    apply_trigger,
    fit_image,
    load_image,
    make_buckets,
    pick_bucket,
    require_items,
    scan,
)


@pytest.mark.parametrize("resolution", [256, 512, 768, 1000, 1024])
def test_buckets(resolution):
    buckets = make_buckets(resolution, 2.0)
    for w, h in buckets:
        assert w % 64 == h % 64 == 0
        assert max(w / h, h / w) <= 2.0
        assert 0.7 * resolution**2 < w * h <= resolution**2
        assert (h, w) in buckets


def test_pick_bucket():
    buckets = make_buckets(1024, 2.0)
    assert pick_bucket(3000, 3000, buckets) == (1024, 1024)
    w, h = pick_bucket(1920, 1080, buckets)
    assert abs(w / h - 16 / 9) < 0.1
    assert pick_bucket(1080, 1920, buckets) == (h, w)
    w, h = pick_bucket(5000, 500, buckets)
    assert 1.7 < w / h <= 2


def test_trigger():
    assert apply_trigger("a [trigger] dog", "sks") == "a sks dog"
    assert apply_trigger("a dog", "sks") == "sks, a dog"
    assert apply_trigger("a sks dog", "sks") == "a sks dog"
    assert apply_trigger("", "sks") == "sks"
    assert apply_trigger("a dog", None) == "a dog"
    assert apply_trigger("a dog", "sks", prepend=False) == "a dog"


def test_image_loading(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6  # rotated by 90 degrees
    Image.new("RGB", (40, 20)).save(tmp_path / "r.jpg", exif=exif)
    assert load_image(tmp_path / "r.jpg").size == (20, 40)
    Image.new("RGBA", (8, 8), (255, 0, 0, 0)).save(tmp_path / "t.png")
    assert load_image(tmp_path / "t.png").getpixel((0, 0)) == (255, 255, 255)
    im = Image.new("RGB", (4, 2))
    im.putpixel((0, 0), (255, 255, 255))
    assert fit_image(im, (4, 2), flip=True).getpixel((3, 0)) == (255, 255, 255)


def test_scan_reports_every_problem(make_config, images):
    (images / "0.txt").unlink()
    (images / "bad.png").write_bytes(b"nope")
    (images / "wide.png").write_bytes(b"")
    Image.new("RGB", (2000, 300)).save(images / "wide.png")
    (images / "wide.txt").write_text("wide")
    Image.new("RGB", (100, 100)).save(images / "small.png")
    (images / "small.txt").write_text("small")
    cfg = load_config(make_config(trigger=None))
    found = scan(cfg)
    errors, warnings = "\n".join(found.errors), "\n".join(found.warnings)
    assert "no caption for" in errors and "bad.png" in errors and "no trigger is set" in errors
    assert "wide.png is 6.7:1" in warnings and "small.png is 100x100" in warnings
    with pytest.raises(DatasetError):
        require_items(cfg)


def test_scan_expands_flips_and_resolutions(make_config, images):
    Image.new("RGB", (900, 900)).save(images / "big.png")
    (images / "big.txt").write_text("big")
    cfg = load_config(make_config(datasets=[{"path": str(images), "flip": True}], resolution=[512, 256]))
    sizes = Counter(i.size for i in require_items(cfg).items if i.path.name == "big.png")
    assert sizes == {(256, 256): 2, (512, 512): 2}
    # The 300px images are too small for 512 and are only used at 256.
    assert {i.size for i in require_items(cfg).items if i.path.name == "0.png"} == {(256, 256)}


def test_batch_plan():
    items = [Item(Path(str(i)), "", (256, 256) if i < 5 else (320, 192), repeats=2 if i == 0 else 1)
             for i in range(8)]
    plan = BatchPlan(items, batch_size=2, seed=1)
    assert plan.batches_per_epoch == 5  # six entries at one size, three at the other
    for epoch in range(3):
        batches = [plan[epoch * 5 + i] for i in range(5)]
        assert all(len({items[i].size for i in b}) == 1 for b in batches)
        assert Counter(i for b in batches for i in b) == {0: 2, **{i: 1 for i in range(1, 8)}}
    # Random access after a restart gives the same schedule.
    assert BatchPlan(items, 2, 1)[13] == plan[13]
    assert [plan[i] for i in range(5)] != [plan[i] for i in range(5, 10)]
