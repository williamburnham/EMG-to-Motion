"""Config loading, seeding, device selection."""
import json
import os
import random

import numpy as np
import torch

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_json(path):
    with open(path) as f:
        return json.load(f)


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def resolve_path(path, base=PROJECT_DIR):
    """Relative paths in config files are relative to the project directory."""
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(base, path))


def load_configs(config_path, model=None, model_config=None):
    """Main config + the selected model's settings file (CLI arguments override config.json)."""
    cfg = load_json(config_path)
    if model:
        cfg["model"] = model
    if model_config:
        cfg["model_config"] = model_config
    mc_path = cfg.get("model_config") or os.path.join("model_configs", f"{cfg['model']}.json")
    mc_path = resolve_path(mc_path)
    if not os.path.isfile(mc_path):
        raise FileNotFoundError(f"Model settings file not found: {mc_path}")
    cfg["model_config"] = mc_path
    return cfg, load_json(mc_path)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name="auto"):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)
