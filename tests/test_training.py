import json
import signal

import numpy as np
import pytest
import torch
from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file

from klein_lora import model
from klein_lora.cli import main
from klein_lora.config import ConfigError, NetworkConfig, TimestepConfig, TrainConfig, load_config
from klein_lora.train import Trainer, lr_factor

CPU = torch.device("cpu")
QUIET = {"every": 0}


@pytest.fixture
def config(make_config, tiny_base):
    def make(*overrides, **train):
        train = {"steps": 4, "warmup_steps": 0, "lr": 1e-2, "dtype": "fp32", **train}
        path = make_config(base_model=str(tiny_base), train=train, network={"rank": 4, "alpha": 4},
                           save=QUIET, sample=QUIET)
        return load_config(path, list(overrides))
    return make


def tiny_transformer(base):
    return Flux2Transformer2DModel.from_pretrained(base, subfolder="transformer")


# --- agreement with the reference pipeline -----------------------------------------------------------


def test_latents_match_the_pipeline(tiny_base):
    vae = model.load_vae(str(tiny_base), torch.float32, CPU)
    pixels = torch.rand(1, 3, 64, 96) * 2 - 1
    pipe = Flux2KleinPipeline(None, vae, None, None, None)
    ours = model.encode_pixels(vae, pixels)
    assert ours.shape == (1, 128, 4, 6)
    torch.testing.assert_close(ours, pipe._encode_vae_image(pixels, None))


def test_loss_matches_what_the_pipeline_asks_of_the_model(tiny_base):
    """Run the real sampler, record its transformer calls, and check that training makes the same call."""
    pipe = Flux2KleinPipeline.from_pretrained(tiny_base)
    calls = []
    pipe.transformer.register_forward_pre_hook(lambda m, a, kw: calls.append(kw), with_kwargs=True)
    embeds = model.encode_prompt(pipe, "hello")
    noise = torch.randn(1, 128, 16, 24)
    pipe(prompt_embeds=embeds, latents=noise, height=256, width=384, num_inference_steps=2, guidance_scale=1.0,
         output_type="latent")
    first = calls[0]
    sigma = first["timestep"]
    # At sigma = 1 the noisy input is the noise itself, exactly as in the sampler's first step.
    torch.testing.assert_close(sigma, torch.ones(1))
    model.flow_loss(pipe.transformer, torch.zeros_like(noise), embeds, noise, sigma)
    ours = calls[-1]
    for key in ("hidden_states", "encoder_hidden_states", "timestep"):
        torch.testing.assert_close(ours[key], first[key])
    for key in ("img_ids", "txt_ids"):
        assert torch.equal(ours[key], first[key]), key


def test_loss_target_is_the_velocity():
    class Perfect:
        dtype = torch.float32

        def __call__(self, hidden_states, **kwargs):
            return (Flux2KleinPipeline._pack_latents(noise - latents),)

    latents, noise = torch.randn(2, 128, 4, 6), torch.randn(2, 128, 4, 6)
    loss = model.flow_loss(Perfect(), latents, torch.zeros(2, 512, 48), noise, torch.tensor([0.2, 0.9]))
    torch.testing.assert_close(loss, torch.zeros(2))


# --- schedule ----------------------------------------------------------------------------------------


def test_sigmas(tiny_base):
    sched = model.load_scheduler(str(tiny_base)).config
    assert model.auto_shift(4096, sched) == pytest.approx(np.exp(1.15))
    assert model.auto_shift(256, sched) == pytest.approx(np.exp(0.5))
    assert model.auto_shift(9999, sched) == pytest.approx(np.exp(1.15))

    def draw(shift, **kw):
        return model.sample_sigmas(20000, TimestepConfig(**kw), shift, torch.Generator().manual_seed(0))

    assert draw(1.0).median() == pytest.approx(0.5, abs=0.02)
    assert draw(3.0).median() == pytest.approx(0.75, abs=0.02)
    assert draw(1.0, sampling="uniform").std() == pytest.approx(12**-0.5, abs=0.01)
    assert 0 < draw(3.0).min() and draw(3.0).max() < 1


def test_lr_factor():
    cfg = TrainConfig(steps=100, warmup_steps=10, lr_schedule="cosine")
    assert lr_factor(0, cfg) == 0.1 and lr_factor(10, cfg) == 1.0
    assert lr_factor(55, cfg) == pytest.approx(0.5) and 0 < lr_factor(99, cfg) < 0.01
    assert lr_factor(3, TrainConfig(steps=5, warmup_steps=50)) == 4 / 50


# --- LoRA --------------------------------------------------------------------------------------------


def test_target_presets(tiny_base):
    m = tiny_transformer(tiny_base)
    count = {name: len(model.resolve_targets(m, name)) for name in model.TARGET_PRESETS}
    assert count == {"attention": 4 + 2 * 2, "attention_text": 8 + 4, "all": 12 + 4}
    assert model.resolve_targets(m, [r".*\.to_q"]) == ["transformer_blocks.0.attn.to_q"]
    with pytest.raises(ConfigError, match="matches no linear layer"):
        model.resolve_targets(m, ["nope"])


def test_export_keeps_its_strength_in_diffusers(config, tiny_base, tmp_path):
    cfg = config("network.alpha=2", "save.dtype=fp32")  # alpha != rank
    m = tiny_transformer(tiny_base)
    inputs = dict(hidden_states=torch.randn(1, 24, 128), encoder_hidden_states=torch.randn(1, 8, 48),
                  timestep=torch.tensor([0.5]), img_ids=torch.zeros(1, 24, 4), txt_ids=torch.zeros(1, 8, 4),
                  return_dict=False)
    with torch.no_grad():
        before = m(**inputs)[0]
        for p in model.add_lora(m, cfg.network):
            p.normal_(std=0.3)
        trained = m(**inputs)[0]
    assert not torch.allclose(before, trained, atol=1e-3)
    path = tmp_path / "x.safetensors"
    model.export_lora(m, cfg, path, step=7)

    pipe = Flux2KleinPipeline.from_pretrained(tiny_base)
    pipe.load_lora_weights(str(tmp_path), weight_name=path.name)
    with torch.no_grad():
        torch.testing.assert_close(pipe.transformer(**inputs)[0], trained, atol=1e-4, rtol=1e-4)
    with safe_open(path, "pt") as f:
        assert f.metadata()["trigger"] == "sks" and f.metadata()["step"] == "7"


# --- whole runs --------------------------------------------------------------------------------------


def test_training_learns_only_the_lora(config):
    cfg = config(steps=60, batch_size=4, caption_dropout=0.0)
    trainer = Trainer(cfg, device=CPU)
    path = trainer.run()
    losses = [json.loads(x)["loss"] for x in (cfg.run_dir / "metrics.jsonl").read_text().splitlines()]
    assert len(losses) == 60
    assert np.mean(losses[-10:]) < 0.9 * np.mean(losses[:10])
    base = tiny_transformer(cfg.base_model).state_dict()
    for name, value in trainer.transformer.state_dict().items():
        if "lora_" not in name:
            assert torch.equal(value, base[name.replace(".base_layer", "")]), name
    assert all(v.dtype == torch.float16 for v in load_file(path).values())


@pytest.mark.parametrize("optimizer", ["adamw", "prodigy"])
def test_resume_is_exact(config, optimizer):
    extra = dict(steps=6, optimizer=optimizer, batch_size=2, grad_accum=2, caption_dropout=0.3)
    tweaks = ["network.dropout=0.1", "save.dtype=fp32"]
    whole = load_file(Trainer(config("name=whole", *tweaks, **extra), device=CPU).run())

    # Save at step 3, train on, "crash", then resume from the save.
    cfg = config("name=split", "save.every=3", *tweaks, **extra)
    first = Trainer(cfg, device=CPU)
    real = first._micro_step
    first._micro_step = lambda n: float("nan") if n == 9 else real(n)
    with pytest.raises(RuntimeError, match="loss became nan"):
        first.run()
    resumed = load_file(Trainer(cfg, resume=True, device=CPU).run())
    for k, v in whole.items():
        assert torch.equal(v, resumed[k]), k
    steps = [json.loads(x)["step"] for x in (cfg.run_dir / "metrics.jsonl").read_text().splitlines()]
    assert steps == [1, 2, 3, 4, 5, 6]


def test_interrupt_saves_and_can_resume(config):
    cfg = config()
    trainer = Trainer(cfg, device=CPU)
    real = trainer._micro_step

    def interrupted(n):
        if n == 1:
            signal.raise_signal(signal.SIGINT)
        return real(n)

    trainer._micro_step = interrupted
    assert trainer.run().name == "run-step000002.safetensors"
    assert Trainer(cfg, resume=True, device=CPU).run().name == "run.safetensors"


def test_cache_is_reused_and_invalidated(config, images, monkeypatch):
    Trainer(config(), device=CPU).run()
    encoded = []
    real = model.encode_pixels
    monkeypatch.setattr(model, "encode_pixels", lambda *a: encoded.append(1) or real(*a))
    Trainer(config("name=two"), device=CPU).run()
    assert not encoded
    Image.new("RGB", (300, 300), "red").save(images / "0.png")
    Trainer(config("name=three"), device=CPU).run()
    assert len(encoded) == 1


def test_run_guards(config):
    with pytest.raises(ConfigError, match="nothing to resume"):
        Trainer(config(), resume=True, device=CPU)
    Trainer(config(), device=CPU).run()
    with pytest.raises(ConfigError, match="already holds a trained run"):
        Trainer(config(), device=CPU)
    with pytest.raises(ConfigError, match="already at step 4"):
        Trainer(config(), resume=True, device=CPU).run()
    with pytest.raises(ConfigError, match="cannot change when resuming"):
        Trainer(config("network.rank=8", "train.steps=9"), resume=True, device=CPU).run()
    with pytest.raises(ConfigError, match="needs a CUDA GPU"):
        Trainer(config("name=q", "train.quantize=nf4"), device=CPU).run()


def test_command_line_end_to_end(make_config, tiny_base, tmp_path, capsys):
    """bf16 autocast, previews, gradient checkpointing, every target, then generation from the result."""
    path = make_config(
        base_model=str(tiny_base), network={"rank": 2, "alpha": 1, "targets": "all"},
        train={"steps": 2, "warmup_steps": 1}, save={"every": 1, "tensorboard": True},
        sample={"every": 1, "prompts": ["a photo of [trigger]"], "width": 256, "height": 320, "steps": 2})
    assert main(["check", str(path)]) == 0
    assert "Ready to train" in capsys.readouterr().out
    assert main(["train", str(path)]) == 0
    run = tmp_path / "out" / "run"
    assert sorted(p.name for p in run.glob("*.safetensors")) == ["run-step000001.safetensors", "run.safetensors"]
    previews = sorted((run / "samples").iterdir())
    assert [p.name for p in previews] == [f"step00000{i}_00.png" for i in range(3)]
    assert Image.open(previews[0]).size == (256, 320)
    assert main(["generate", "a photo of sks", "--lora", str(run / "run.safetensors"), "--model", str(tiny_base),
                 "--width", "256", "--height", "256", "--steps", "2", "--count", "2",
                 "--out", str(tmp_path / "gen")]) == 0
    assert len(list((tmp_path / "gen").iterdir())) == 2


def test_command_line_errors(tmp_path, capsys):
    path = tmp_path / "new" / "c.yaml"
    assert main(["init", str(path)]) == 0
    assert main(["init", str(path)]) == 2
    assert main(["check", str(path)]) == 1  # the template's dataset folder does not exist
    assert main(["train", str(path)]) == 2
    assert "dataset folder not found" in capsys.readouterr().err


def test_network_defaults_are_neutral():
    n = NetworkConfig()
    assert n.alpha == n.rank
