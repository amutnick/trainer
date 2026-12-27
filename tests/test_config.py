from importlib import resources

import pytest
import yaml

from klein_lora.config import Config, ConfigError, DatasetConfig, load_config


def test_template_matches_the_defaults(tmp_path):
    text = resources.files("klein_lora").joinpath("template.yaml").read_text("utf-8")
    path = tmp_path / "c.yaml"
    path.write_text(text)
    assert load_config(path) == Config(name="my_lora", datasets=[DatasetConfig("datasets/my_images")])


def test_overrides_and_scientific_notation(make_config):
    cfg = load_config(make_config(), ["train.lr=5e-5", "network.rank=8", "network.targets=[a, b]",
                                      "timesteps.shift=2"])
    assert cfg.train.lr == 5e-5 and cfg.network.rank == 8
    assert cfg.network.targets == ["a", "b"] and cfg.timesteps.shift == 2


def test_override_does_not_leak_through_yaml_anchors(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("name: a\ndatasets: [{path: x}]\nsave: &off {every: 0}\nsample: *off\n")
    cfg = load_config(path, ["save.every=5"])
    assert cfg.save.every == 5 and cfg.sample.every == 0


@pytest.mark.parametrize("override, message", [
    ("train.learning_rate=1", "unknown setting: train.learning_rate"),
    ("train.steps=lots", "train.steps: expected int"),
    ("train.steps=true", "train.steps: expected int"),
    ("train.optimizer=sgd", "train.optimizer"),
    ("train.lr=.nan", "train.lr"),
    ("sample.width=1000", "sample.width"),
    ("timesteps.shift=high", "timesteps.shift"),
    ("sample={prompts: [a, b, c], images: [x, y]}", "sample.images"),
    ("name=../escape", "name"),
    ("datasets=[]", "datasets"),
    ("datasets=[{repeats: 2}]", "missing required setting: datasets[0].path"),
    ("train.lr", "expected key=value"),
])
def test_bad_settings_are_rejected(make_config, override, message):
    with pytest.raises(ConfigError) as e:
        load_config(make_config(), [override])
    assert message in str(e.value)


def test_unreadable_files(tmp_path):
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "missing.yaml")
    (tmp_path / "bad.yaml").write_text("a: [")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(tmp_path / "bad.yaml")
    (tmp_path / "list.yaml").write_text(yaml.safe_dump([1]))
    with pytest.raises(ConfigError, match="mapping"):
        load_config(tmp_path / "list.yaml")
