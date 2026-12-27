"""A randomly initialised miniature klein with the real module classes, small enough to train on a CPU."""

import pytest
import torch
import yaml
from PIL import Image

CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


@pytest.fixture(scope="session")
def tiny_base(tmp_path_factory):
    from diffusers import (
        AutoencoderKLFlux2,
        FlowMatchEulerDiscreteScheduler,
        Flux2KleinPipeline,
        Flux2Transformer2DModel,
    )
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import Qwen2TokenizerFast, Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    vocab = {c: i for i, c in enumerate(sorted(ByteLevel.alphabet()))}
    for special in ("<|endoftext|>", "<|im_start|>", "<|im_end|>"):
        vocab[special] = len(vocab)
    tokenizer = Qwen2TokenizerFast(vocab=vocab, merges=[], pad_token="<|endoftext|>",
                                   additional_special_tokens=["<|im_start|>", "<|im_end|>"])
    tokenizer.chat_template = CHAT_TEMPLATE
    text_encoder = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(vocab), hidden_size=16, intermediate_size=16, num_hidden_layers=28,
        num_attention_heads=2, num_key_value_heads=2, head_dim=8))
    blocks = 4
    vae = AutoencoderKLFlux2(
        block_out_channels=(4,) * blocks, layers_per_block=1, latent_channels=32, norm_num_groups=2,
        down_block_types=("DownEncoderBlock2D",) * blocks, up_block_types=("UpDecoderBlock2D",) * blocks)
    vae.bn.running_mean.normal_()
    vae.bn.running_var.uniform_(0.5, 2.0)
    transformer = Flux2Transformer2DModel(
        in_channels=128, num_layers=1, num_single_layers=2, attention_head_dim=16, num_attention_heads=2,
        joint_attention_dim=48, timestep_guidance_channels=16, axes_dims_rope=(4, 4, 4, 4), guidance_embeds=False)
    scheduler = FlowMatchEulerDiscreteScheduler(
        shift=3.0, use_dynamic_shifting=True, base_shift=0.5, max_shift=1.15, base_image_seq_len=256,
        max_image_seq_len=4096)
    path = tmp_path_factory.mktemp("base")
    Flux2KleinPipeline(scheduler, vae, text_encoder, tokenizer, transformer).save_pretrained(path)
    return path


@pytest.fixture
def images(tmp_path):
    folder = tmp_path / "images"
    folder.mkdir()
    for i, size in enumerate([(300, 300), (320, 310), (420, 260), (260, 420)]):
        Image.linear_gradient("L").resize(size).convert("RGB").save(folder / f"{i}.png")
        (folder / f"{i}.txt").write_text(f"picture {i} of [trigger]")
    return folder


@pytest.fixture
def references(tmp_path, images):
    """A "before" image for every image, in another format to show that only the name has to match."""
    folder = tmp_path / "before"
    folder.mkdir()
    for path in images.glob("*.png"):
        with Image.open(path) as im:
            im.rotate(180).save(folder / f"{path.stem}.jpg")
    return folder


@pytest.fixture
def make_config(tmp_path, images):
    """Write a config file; keyword arguments replace or extend top-level sections."""

    def make(**changes):
        data = {"name": "run", "output_dir": str(tmp_path / "out"), "trigger": "sks",
                "datasets": [{"path": str(images)}], "resolution": [256]}
        for key, value in changes.items():
            data[key] = value
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(data))
        return path

    return make
