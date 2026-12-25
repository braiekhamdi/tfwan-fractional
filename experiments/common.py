"""Shared helpers for the experiment scripts."""
import argparse
import dataclasses
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tfwan import Config  # noqa: E402

torch.set_default_dtype(torch.float64)


def add_config_args(ap: argparse.ArgumentParser):
    """Expose every field of Config as --field (type and default taken from the dataclass)."""
    for f in dataclasses.fields(Config):
        default = f.default
        if isinstance(default, bool):
            ap.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"), default=default)
        else:
            ap.add_argument(f"--{f.name}", type=type(default), default=default)


def config_from_args(args) -> Config:
    return Config(**{f.name: getattr(args, f.name) for f in dataclasses.fields(Config)})


def set_threads(n=None):
    if n:
        torch.set_num_threads(int(n))


def dump_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
