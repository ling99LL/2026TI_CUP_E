"""Configuration loading with safe local overrides."""

import copy
import os

import yaml


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config.yaml")
SYSTEM_CONFIG_PATH = "/etc/jetson-puzzle/config.yaml"


def _deep_merge(base, override):
    for key, value in (override or {}).items():
        if (
            key in base
            and isinstance(base[key], dict)
            and isinstance(value, dict)
        ):
            _deep_merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def _read_yaml(path):
    with open(path, "r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    return payload or {}


def load_config(config_path=None):
    config = _read_yaml(DEFAULT_CONFIG_PATH)
    paths = []
    if os.path.isfile(SYSTEM_CONFIG_PATH):
        paths.append(SYSTEM_CONFIG_PATH)
    environment_path = os.environ.get("PUZZLE_CONFIG")
    if environment_path:
        paths.append(environment_path)
    if config_path:
        paths.append(config_path)

    for path in paths:
        _deep_merge(config, _read_yaml(path))

    data_dir = os.path.expanduser(config["system"]["data_dir"])
    config["system"]["data_dir"] = data_dir
    config["vision"]["background_path"] = os.path.expanduser(
        config["vision"]["background_path"]
    )
    return config

