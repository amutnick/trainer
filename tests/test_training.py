import json
import signal
from pathlib import Path

import numpy as np
import pytest
import torch
from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline, Flux2Transformer2DModel
from PIL import Image, ImageChops, ImageStat
from safetensors import safe_open
from safetensors.torch import load_file

from klein_lora import cache, model
from klein_lora.cli import main
from klein_lora.config import ConfigError, NetworkConfig, TimestepConfig, TrainConfig, load_config
from klein_lora.data import fit_image, load_image
from klein_lora.generate import generate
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


def test_edit_loss_matches_what_the_pipeline_asks_of_the_model(tiny_base):
    pipe = Flux2KleinPipeline.from_pretrained(tiny_base)
    calls = []
    pipe.transformer.register_forward_pre_hook(lambda m, a, kw: calls.append(kw), with_kwargs=True)
    embeds = model.encode_prompt(pipe, "make it blue")
    noise = torch.randn(1, 128, 16, 24)
    before = Image.effect_noise((384, 256), 80).convert("RGB")
    pipe(image=before, prompt_embeds=embeds, latents=noise, height=256, width=384, num_inference_steps=1,
         guidance_scale=1.0, output_type="latent")
    pixels = torch.from_numpy(np.array(before)).permute(2, 0, 1)[None].float() / 127.5 - 1
    reference = model.encode_pixels(pipe.vae, pixels)
    model.flow_loss(pipe.transformer, torch.zeros_like(noise), embeds, noise, torch.ones(1), reference)
    theirs, ours = calls
    assert ours["hidden_states"].shape == (1, 2 * 16 * 24, 128)
    torch.testing.assert_close(ours["hidden_states"], theirs["hidden_states"], atol=1e-4, rtol=1e-4)
    for key in ("img_ids", "txt_ids"):
        assert torch.equal(ours[key], theirs[key]), key


def test_edit_loss_ignores_the_output_for_reference_tokens():
    class Perfect:
        dtype = torch.float32

        def __call__(self, hidden_states, **kwargs):
            velocity = Flux2KleinPipeline._pack_latents(noise - latents)
            return (torch.cat([velocity, torch.full_like(velocity, 99)], dim=1),)

    latents, noise, reference = torch.randn(3, 2, 128, 4, 6)
    loss = model.flow_loss(Perfect(), latents, torch.zeros(2, 512, 48), noise, torch.tensor([0.2, 0.9]), reference)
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


@pytest.mark.parametrize(("optimizer", "dtype"), [("adamw", "fp32"), ("prodigy", "fp32"), ("adamw", "fp16")])
def test_resume_is_exact(config, optimizer, dtype):
    extra = dict(steps=6, optimizer=optimizer, dtype=dtype, batch_size=2, grad_accum=2, caption_dropout=0.3)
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


# --- fp16 --------------------------------------------------------------------------------------------


def test_auto_dtype_avoids_emulated_bf16(monkeypatch):
    cuda = torch.device("cuda")
    for native, expected in ((True, torch.bfloat16), (False, torch.float16)):
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation, native=native: native)
        assert model.training_dtype("auto", cuda) == expected
        assert model.training_dtype("auto", CPU) == model.training_dtype("bf16", cuda) == torch.bfloat16
    assert model.helper_dtype("auto") == model.helper_dtype("fp16") == torch.bfloat16


@pytest.mark.parametrize("cause", ["embedders", "gates"])
def test_fp16_survives_values_beyond_its_range(config, cause):
    """In the real model, gate * output takes some text tokens to 87000 between blocks, and fp16 ends at 65504."""
    inputs = (torch.randn(1, 128, 16, 16), 16384 * torch.randn(1, 512, 48).clamp(-3, 3), torch.randn(1, 128, 16, 16),
              torch.tensor([0.7]))
    losses, peaks, factors = {}, [], [0]
    for dtype in ("fp32", "fp16"):
        transformer = model.load_transformer(config(dtype=dtype), CPU)
        if cause == "embedders":
            for layer in (transformer.x_embedder, transformer.context_embedder):
                layer.weight.data *= 1e6
        else:  # each factor fits in fp16, but their product does not
            modulation, output = transformer.double_stream_modulation_txt, transformer.transformer_blocks[0].ff_context
            modulation.linear.weight.data[-32:] *= 2000  # the MLP gate: the last of six groups of 32
            output.linear_out.weight.data *= 2000
            for layer in (modulation.linear, output.linear_out):
                layer.register_forward_hook(lambda module, args, output: factors.append(output.abs().max().item()))
        transformer.single_transformer_blocks[0].register_forward_pre_hook(
            lambda module, args, kwargs: peaks.append(kwargs["hidden_states"].abs().max().item()), with_kwargs=True)
        losses[dtype] = model.flow_loss(transformer, *inputs).item()
    assert max(factors) < 65504 < min(peaks)
    assert losses["fp16"] == pytest.approx(losses["fp32"], rel=5e-3)


def test_half_precision_gradients_match_fp32(config):
    """Compared at identical weights: whole runs drift apart, as Adam amplifies rounding in tiny gradients."""
    gradients = {}
    for dtype in ("fp32", "bf16", "fp16"):
        trainer = Trainer(config(f"name={dtype}", dtype=dtype, steps=1), device=CPU)
        trainer.run()
        torch.manual_seed(0)
        for p in trainer.params:
            p.data = 0.02 * torch.randn_like(p)
        steps = []
        for step in range(5):
            trainer._gradients(step)
            steps.append(torch.cat([p.grad.flatten() for p in trainer.params]))
            trainer.optimizer.zero_grad()
            trainer.scaler.update(trainer.scaler.get_scale())
        gradients[dtype] = steps
    for dtype, limit in (("bf16", 0.05), ("fp16", 0.01)):  # rounded timesteps or unscaled fp16 give 0.1 or more
        for half, full in zip(gradients[dtype], gradients["fp32"], strict=True):
            assert (half - full).norm() / full.norm() < limit, dtype


def test_fp16_gradient_overflow_redoes_the_step(config):
    cfg = config(dtype="fp16", steps=3)
    normal = load_file(Trainer(cfg, device=CPU).run())
    trainer = Trainer(config("name=overflow", dtype="fp16", steps=3), device=CPU)
    trainer.scaler = torch.amp.GradScaler("cpu", init_scale=2.0**60)
    calls, real = [], trainer._micro_step
    trainer._micro_step = lambda n: calls.append(n) or real(n)
    result = load_file(trainer.run())
    assert calls[0] == calls[1] == 0 and calls[-2:] == [1, 2]  # only the first step was repeated
    assert trainer.scaler.get_scale() < 2.0**60
    for k, v in normal.items():
        torch.testing.assert_close(result[k], v, rtol=0.05, atol=1e-3)


def test_a_bf16_run_can_continue_in_fp16_and_back(config):
    Trainer(config(dtype="bf16", steps=2), device=CPU).run()
    path = config(dtype="fp16", steps=4).run_dir / "resume.pt"
    state = torch.load(path)
    del state["scaler"]  # as saved before fp16 was supported
    torch.save(state, path)
    Trainer(config(dtype="fp16", steps=4), resume=True, device=CPU).run()
    Trainer(config(dtype="bf16", steps=6), resume=True, device=CPU).run()
    assert torch.load(path)["step"] == 6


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


def test_continuing_a_finished_run_keeps_its_lora(config):
    """Every finished version survives, whether or not the run that continues it gets to the end."""
    finished = {}
    for steps in (2, 3, 5):
        final = Trainer(config(steps=steps), resume=steps > 2, device=CPU).run()
        finished[steps] = final.read_bytes()
    assert len(set(finished.values())) == 3
    assert sorted(p.name for p in final.parent.iterdir() if p.suffix in (".safetensors", ".tmp")) == [
        "run-step000002.safetensors", "run-step000003.safetensors", "run.safetensors"]
    for steps in (2, 3):
        assert (final.parent / f"run-step{steps:06d}.safetensors").read_bytes() == finished[steps]

    trainer = Trainer(config(steps=9), resume=True, device=CPU)
    trainer._loop = lambda start, stop: 1 / 0
    with pytest.raises(ZeroDivisionError):
        trainer.run()
    assert (final.parent / "run-step000005.safetensors").read_bytes() == final.read_bytes() == finished[5]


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


def test_training_survives_a_drive_that_loses_files_for_a_moment(config, monkeypatch, capsys):
    calm = load_file(Trainer(config("name=calm"), device=CPU).run())
    real, failed = Path.read_bytes, []

    def flaky(path):
        if ".cache" in path.parts and path not in failed:
            failed.append(path)
            raise FileNotFoundError(path)
        return real(path)

    monkeypatch.setattr(Path, "read_bytes", flaky)
    monkeypatch.setattr(cache, "RETRY_WAITS", (0, 0))
    shaken = load_file(Trainer(config("name=shaken"), device=CPU).run())
    assert {p.parent.name for p in failed} == {"latents", "prompts"}
    assert "trying again" in capsys.readouterr().out
    assert all(torch.equal(calm[k], shaken[k]) for k in calm)

    monkeypatch.setattr(Path, "read_bytes", lambda path: real(path.parent / "gone"))
    with pytest.raises(FileNotFoundError):
        cache._read(failed[0])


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


@pytest.mark.parametrize("dtype", ["auto", "fp16"])
def test_command_line_end_to_end(make_config, tiny_base, tmp_path, capsys, monkeypatch, dtype):
    """Autocast, previews, gradient checkpointing, every target, then generation from the result."""
    decoded, real = [], AutoencoderKLFlux2.decode

    def decode(self, *args, **kwargs):
        self.decoder.conv_out.register_forward_hook(lambda module, args, output: decoded.append(output.dtype))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(AutoencoderKLFlux2, "decode", decode)
    path = make_config(
        base_model=str(tiny_base), network={"rank": 2, "alpha": 1, "targets": "all"},
        train={"steps": 2, "warmup_steps": 1, "dtype": dtype}, save={"every": 1, "tensorboard": True},
        sample={"every": 1, "prompts": ["a photo of [trigger]"], "width": 256, "height": 320, "steps": 2})
    assert main(["check", str(path)]) == 0
    assert "Ready to train" in capsys.readouterr().out
    assert main(["train", str(path)]) == 0
    assert f"training in {'float16' if dtype == 'fp16' else 'bfloat16'}" in capsys.readouterr().out
    assert set(decoded) == {torch.bfloat16}  # the VAE never runs in fp16
    run = tmp_path / "out" / "run"
    assert sorted(p.name for p in run.glob("*.safetensors")) == ["run-step000001.safetensors", "run.safetensors"]
    previews = sorted((run / "samples").iterdir())
    assert [p.name for p in previews] == [f"step00000{i}_00.png" for i in range(3)]
    assert Image.open(previews[0]).size == (256, 320)
    assert main(["generate", "a photo of sks", "sks at the beach", "--lora", str(run / "run.safetensors"), "--model",
                 str(tiny_base), "--width", "256", "--height", "256", "--steps", "2", "--count", "2",
                 "--out", str(tmp_path / "gen")]) == 0
    assert sorted(p.name for p in (tmp_path / "gen").iterdir()) == [
        f"run_seed{seed}_{n:02d}.png" for seed in (42, 43) for n in range(2)]


def test_generate_gives_the_same_picture_in_every_precision(config, tiny_base, tmp_path):
    """Including the LoRA and its strength, and compared with the whole pipeline loaded in one piece."""
    lora = Trainer(config(steps=20, lr=5e-2), device=CPU).run()
    pipe = Flux2KleinPipeline.from_pretrained(tiny_base, dtype=torch.float32)
    options = {"width": 256, "height": 256}

    def reference():
        seed = torch.Generator().manual_seed(42)
        return pipe(prompt="sks", **options, num_inference_steps=4, generator=seed).images[0]

    plain = reference()
    pipe.load_lora_weights(str(lora.parent), weight_name=lora.name, adapter_name="lora")
    pipe.set_adapters("lora", 0.5)
    expected = reference()

    def difference(a, b):
        return max(ImageStat.Stat(ImageChops.difference(a, b)).mean)

    assert difference(plain, expected) > 10
    for dtype, tolerance in (("fp32", 0), ("fp16", 2), ("bf16", 3)):
        (path,) = generate(["sks"], str(tiny_base), tmp_path / dtype, lora=lora, scale=0.5, steps=4, dtype=dtype,
                           device=CPU, **options)
        assert difference(Image.open(path), expected) <= tolerance


def test_edit_training_pairs_each_target_with_its_own_reference(make_config, tiny_base, images, references,
                                                                monkeypatch):
    path = make_config(base_model=str(tiny_base), save=QUIET, sample=QUIET,
                       datasets=[{"path": str(images), "reference_path": str(references), "flip": True}],
                       train={"steps": 8, "batch_size": 2, "dtype": "fp32", "caption_dropout": 0.0})
    trainer = Trainer(load_config(path), device=CPU)
    seen, real = [], model.flow_loss

    def spy(transformer, latents, prompts, noise, sigmas, reference):
        seen.extend(zip(latents, reference, strict=True))
        return real(transformer, latents, prompts, noise, sigmas, reference)

    monkeypatch.setattr(model, "flow_loss", spy)
    trainer.run()
    vae = model.load_vae(str(tiny_base), torch.float32, CPU)

    def encode(file, item):
        pixels = np.array(fit_image(load_image(file), item.size, item.flip))
        return model.encode_pixels(vae, torch.from_numpy(pixels).permute(2, 0, 1)[None].float() / 127.5 - 1)[0]

    expected = [(encode(i.path, i), encode(references / f"{i.path.stem}.jpg", i)) for i in trainer.items]
    assert len(seen) >= len(expected) == 8
    for target, reference in seen:
        assert any(target.shape == t.shape and torch.allclose(target, t, atol=1e-4)
                   and torch.allclose(reference, r, atol=1e-4) for t, r in expected)


def test_edit_command_line_end_to_end(make_config, tiny_base, images, references, tmp_path, capsys):
    before = references / "2.jpg"  # 420x260
    path = make_config(
        base_model=str(tiny_base), datasets=[{"path": str(images), "reference_path": str(references)}],
        train={"steps": 2}, save=QUIET,
        sample={"every": 2, "prompts": ["one", "two"], "images": [str(before)], "width": 256, "height": 256,
                "steps": 2})
    assert main(["check", str(path)]) == 0
    assert "4 images (4 edit pairs)" in capsys.readouterr().out
    assert main(["train", str(path)]) == 0
    run = tmp_path / "out" / "run"
    previews = sorted((run / "samples").iterdir())
    assert len(previews) == 4
    assert Image.open(previews[0]).size == (320, 192)  # the shape follows the reference
    out = tmp_path / "gen"
    command = ["generate", "x", "--lora", str(run / "run.safetensors"), "--model", str(tiny_base), "--steps", "1",
               "--out", str(out)]
    assert main([*command, "--image", str(before), "--image", str(images / "0.png")]) == 0
    (result,) = out.iterdir()
    assert Image.open(result).size == (416, 256)
    assert main([*command, "--image", "missing.png"]) == 2
    assert main(["train", str(path), "--set", "name=b", "--set", "sample.images=[missing.png]"]) == 2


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
