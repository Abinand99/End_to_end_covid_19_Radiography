import pytest

from src.utils.config import Config, apply_overrides, load_config, validate_config


def test_default_config_loads_with_correct_types():
    config = load_config()
    assert config["data"]["classes"] == ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]
    assert isinstance(config["training"]["weight_decay"], float)
    assert config["training"]["weight_decay"] == pytest.approx(1e-4)
    assert isinstance(config["training"]["learning_rate"], float)
    assert config["data"]["val_size"] + config["data"]["test_size"] < 1


def test_overrides_are_parsed_as_yaml_and_do_not_mutate_input():
    base = {"training": {"num_epochs": 25}, "device": "cuda"}
    result = apply_overrides(
        base,
        ["training.num_epochs=3", "device=cpu", "model.pretrained=false", "transforms.train.resize=[32, 32]"],
    )
    assert result["training"]["num_epochs"] == 3
    assert result["device"] == "cpu"
    assert result["model"]["pretrained"] is False
    assert result["transforms"]["train"]["resize"] == [32, 32]
    assert base == {"training": {"num_epochs": 25}, "device": "cuda"}


def test_load_config_applies_overrides():
    config = load_config(overrides=["training.batch_size=4"])
    assert config["training"]["batch_size"] == 4


def test_invalid_override_raises():
    with pytest.raises(ValueError):
        apply_overrides({}, ["no_equals_sign"])


@pytest.mark.parametrize("val_size,test_size", [(0.5, 0.5), (0.0, 0.2), (0.2, 1.2)])
def test_invalid_split_sizes_raise(val_size, test_size):
    config = load_config()
    config["data"]["val_size"], config["data"]["test_size"] = val_size, test_size
    with pytest.raises(ValueError):
        validate_config(config)


def test_string_weight_decay_is_coerced_to_float():
    config = load_config()
    config["training"]["weight_decay"] = "1e-4"  # what PyYAML returns for an unquoted 1e-4
    assert validate_config(config)["training"]["weight_decay"] == pytest.approx(1e-4)


def test_missing_section_raises():
    with pytest.raises(ValueError, match="missing required sections"):
        validate_config({"data": {}})


def test_config_wrapper_attribute_access():
    cfg = Config({"training": {"batch_size": 32}, "device": "cpu"})
    assert cfg.training.batch_size == 32
    assert cfg.device == "cpu"
    assert cfg["device"] == "cpu"
    assert "training" in cfg
    with pytest.raises(AttributeError):
        _ = cfg.missing
