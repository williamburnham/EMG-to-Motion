"""Checkpoint saving / loading."""
import os

import torch


def save_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None, **extra):
    state = {"model": model.state_dict(), **extra}
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    if scaler is not None:
        state["scaler"] = scaler.state_dict()
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)          # atomic: a crash never leaves a half-written checkpoint


def load_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None, map_location="cpu"):
    state = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(state["model"])
    for obj, key in [(optimizer, "optimizer"), (scheduler, "scheduler"), (scaler, "scaler")]:
        if obj is not None and key in state:
            obj.load_state_dict(state[key])
    return state


def resolve_checkpoint(run_dir, which="best"):
    """'best' | 'last' | 'epoch_0050' | explicit path -> file path."""
    if os.path.isfile(which):
        return which
    name = which if which.endswith(".pt") else which + ".pt"
    for p in (os.path.join(run_dir, "checkpoints", name), os.path.join(run_dir, name)):
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"No checkpoint '{which}' in {run_dir}/checkpoints")
