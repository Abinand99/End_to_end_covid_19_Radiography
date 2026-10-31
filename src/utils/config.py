"""Configuration loading helpers."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = "configs/config.yaml"

REQUIRED_SECTIONS = ("data", "training", "model", "transforms", "paths")


class Config:
    """Thin attribute-style wrapper around a configuration dictionary.

    >>> cfg = Config({"training": {"batch_size": 32}})
    >>> cfg.training.batch_size
    32
    """

    def __init__(self, config_dict: Optional[Dict[str, Any]] = None):
        # Bypass __getattr__ while setting the backing dict.
        object.__setattr__(self, "config", config_dict or {})

    def __getattr__(self, name: str) -> Any:
        config = object.__getattribute__(self, "config")
        if name in config:
            value = config[name]
            return Config(value) if isinstance(value, dict) else value
        raise AttributeError(f"config has no attribute '{name}'")

    def __getitem__(self, key: str) -> Any:
        return self.config[key]

    def __contains__(self, key: str) -> bool:
        return key in self.config

    def get(self, key: str, default: Any = None) -> Any:
        return self.config.get(key, default)

    @classmethod
    def from_yaml(cls, file_path: str) -> "Config":
        with open(file_path, "r") as f:
            config_dict = yaml.safe_load(f)
        return cls(config_dict)

    @classmethod
    def from_json(cls, file_path: str) -> "Config":
        with open(file_path) as f:
            config_dict = json.load(f)
        return cls(config_dict)

    def to_dict(self) -> Dict[str, Any]:
        return self.config


def resolve_config_path(path: Optional[str] = None) -> Path:
    """Find the config file.

    Order: explicit ``path`` -> ``$CONFIG_PATH`` -> ``configs/config.yaml`` relative to the
    working directory -> the copy shipped next to this package.
    """
    candidate = path or os.environ.get("CONFIG_PATH") or DEFAULT_CONFIG_PATH
    candidate = Path(candidate)
    if candidate.exists():
        return candidate
    if not candidate.is_absolute() and (PROJECT_ROOT / candidate).exists():
        return PROJECT_ROOT / candidate
    raise FileNotFoundError(f"Config file not found: {candidate}")


def _parse_override(override: str):
    if "=" not in override:
        raise ValueError(f"Override must look like 'section.key=value', got: {override!r}")
    key, raw_value = override.split("=", 1)
    key = key.strip()
    if not key:
        raise ValueError(f"Override has an empty key: {override!r}")
    # YAML parsing gives us ints, floats, bools, lists ... for free.
    return key.split("."), yaml.safe_load(raw_value)


def apply_overrides(config: Dict[str, Any], overrides: Optional[Iterable[str]]) -> Dict[str, Any]:
    """Return a copy of ``config`` with ``section.key=value`` overrides applied."""
    config = copy.deepcopy(config)
    for override in overrides or []:
        keys, value = _parse_override(override)
        node = config
        for key in keys[:-1]:
            if not isinstance(node.get(key), dict):
                node[key] = {}
            node = node[key]
        node[keys[-1]] = value
    return config


def validate_config(config: Dict[str, Any]) -> Dict[str, Any]:
    missing = [section for section in REQUIRED_SECTIONS if section not in config]
    if missing:
        raise ValueError(f"Config is missing required sections: {missing}")

    data = config["data"]
    if not data.get("classes"):
        raise ValueError("data.classes must list at least one class")
    val_size, test_size = float(data["val_size"]), float(data["test_size"])
    if not (0 < val_size < 1 and 0 < test_size < 1 and val_size + test_size < 1):
        raise ValueError(
            "data.val_size and data.test_size must be in (0, 1) and sum to less than 1, "
            f"got val_size={val_size}, test_size={test_size}"
        )

    training = config["training"]
    for key in ("learning_rate", "weight_decay"):
        # Guard against YAML gotchas such as `1e-4` being parsed as a string.
        training[key] = float(training[key])
    return config


def load_config(path: Optional[str] = None, overrides: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Load, override and validate the YAML configuration."""
    with open(resolve_config_path(path), "r") as f:
        config = yaml.safe_load(f) or {}
    config = apply_overrides(config, overrides)
    return validate_config(config)
