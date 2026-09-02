"""Small shared helper: load a YAML config into an attribute-accessible object."""

import yaml


class Cfg(dict):
    """dict that also supports cfg.foo.bar access, recursively."""
    def __getattr__(self, key):
        try:
            val = self[key]
        except KeyError as e:
            raise AttributeError(key) from e
        return Cfg(val) if isinstance(val, dict) else val

    def __setattr__(self, key, value):
        self[key] = value


def load_config(path):
    with open(path) as f:
        raw = yaml.safe_load(f)
    return Cfg(raw)


def resolve_device(device_str):
    import torch
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)
