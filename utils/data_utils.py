"""Shared data utilities: loading, EMG/motion alignment, splits, normalisation, datasets.

One *sample* is a paired clip:
    emg          [T, 5, 20] float32  processed EMG (uV), 5 samples per motion frame
    motion       [T, 263]   float32  HumanML3D vector
    emg_mask     [20] bool           channel actually recorded (unrecorded = all zeros)
    joint_mask   [22] bool           joint actually measured (unmeasured = all zeros)
    meta         dict                parsed file name (subdataset, class, participant, ...)
"""
import json
import math
import os
import random
import re
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from .motion_utils import (EMG_PER_FRAME, FEATURE_BLOCKS, MOTION_DIM,
                           feature_mask_from_joint_mask, joint_mask_from_motion)

N_EMG = 20
NAME_RE = re.compile(r"^(?P<mirror>M?)(?P<sub>[0-9A-Z]+)-(?P<cls>[A-Za-z]+)-(?P<action>[A-Za-z]+)"
                     r"-(?P<participant>\d{4})-(?P<rep>\d{2})(?P<clip>\d{2})$")


# --------------------------------------------------------------------------- names
def parse_name(name):
    """'M138H-Hlth-GaitGr-0018-0100' -> dict with subdataset, class, participant, ..."""
    m = NAME_RE.match(name)
    if m is None:
        raise ValueError(f"Unrecognised clip name: {name}")
    d = m.groupdict()
    return {
        "name": name,
        "mirrored": d["mirror"] == "M",
        "subdataset": d["sub"],
        "cls": d["cls"],
        "action": d["action"],
        "participant": f"{d['sub']}-{d['participant']}",  # mirror shares the participant
        "trial": f"{d['sub']}-{d['participant']}-{d['rep']}",
        "clip": d["clip"],
    }


# --------------------------------------------------------------------------- loading
def list_pairs(data_dir, use_mirrored=True):
    """Names of clips that have both EMG and motion."""
    emg_dir = os.path.join(data_dir, "emg")
    mot_dir = os.path.join(data_dir, "motion", "new_joint_vecs")
    if not os.path.isdir(emg_dir) or not os.path.isdir(mot_dir):
        raise FileNotFoundError(f"Expected emg/ and motion/new_joint_vecs/ under {data_dir}")
    mot = {f[:-4] for f in os.listdir(mot_dir) if f.endswith(".npy")}
    names = sorted(f[:-4] for f in os.listdir(emg_dir) if f.endswith(".npy") and f[:-4] in mot)
    if not use_mirrored:
        names = [n for n in names if not n.startswith("M")]
    return names


def emg_to_frames(emg, T=None):
    """Processed EMG [20, N] at 100 Hz -> ([T, 5, 20] float32, channel mask [20] bool).

    T defaults to N // 5 (whole frames only). A channel that is all zeros is 'unrecorded'.
    """
    emg = np.asarray(emg, dtype=np.float32)
    if emg.ndim != 2 or emg.shape[0] != N_EMG:
        raise ValueError(f"EMG must be [{N_EMG}, N] (channels first), got {emg.shape}")
    T = emg.shape[1] // EMG_PER_FRAME if T is None else T
    need = EMG_PER_FRAME * T
    if emg.shape[1] < need:
        raise ValueError(f"EMG has {emg.shape[1]} samples, need >= {need}")
    frames = np.ascontiguousarray(emg[:, :need].T.reshape(T, EMG_PER_FRAME, N_EMG))
    return frames, ~np.all(frames == 0, axis=(0, 1))


def load_sample(data_dir, name):
    motion = np.load(os.path.join(data_dir, "motion", "new_joint_vecs", name + ".npy")).astype(np.float32)
    emg = np.load(os.path.join(data_dir, "emg", name + ".npy"))  # [20, N]
    # The 263-dim vector has T = (original frames - 1); the EMG covers all original frames,
    # i.e. N = 5 * (T + 1). Keep the first 5*T samples so EMG sample block t <-> frame t.
    try:
        emg, emg_mask = emg_to_frames(emg, motion.shape[0])
    except ValueError as e:
        raise ValueError(f"{name}: {e}") from e
    joint_mask = joint_mask_from_motion(torch.from_numpy(motion)).numpy()
    return {"name": name, "meta": parse_name(name), "emg": emg,
            "motion": motion, "emg_mask": emg_mask, "joint_mask": joint_mask}


def load_dataset(data_dir, names=None, use_mirrored=True, desc="Loading clips"):
    """Load paired clips into memory (the whole build is ~1 GB as float32)."""
    if names is None:
        names = list_pairs(data_dir, use_mirrored)
    return [load_sample(data_dir, n) for n in tqdm(names, desc=desc, unit="clip", dynamic_ncols=True)]


# --------------------------------------------------------------------------- splits
def _split_participants(parts, fractions, rng):
    """Split a list of participant ids into len(fractions) groups (by count, rounded)."""
    parts = sorted(parts)
    rng.shuffle(parts)
    n = len(parts)
    sizes = [int(round(f * n)) for f in fractions[1:]]
    # every non-train group gets at least one participant if there are enough to spare
    sizes = [max(s, 1) if n - sum(sizes) > 1 else s for s in sizes]
    out, start = [], 0
    for s in sizes:
        out.append(parts[start:start + s])
        start += s
    return [parts[start:]] + out


def make_split(samples, mode="subdataset", seed=42, test_subdatasets=("10KH", "10KS"),
               val_fraction=0.15, test_fraction=0.15):
    """Return {'train': [names], 'val': [...], 'test': [...]}.

    Always participant-disjoint, and a clip and its mirror always land in the same split.
      mode='participant': per sub-dataset, participants are split train/val/test.
      mode='subdataset':  `test_subdatasets` form the test set; the remaining sub-datasets
                          are split train/val by participant.
    """
    rng = random.Random(seed)
    by_sub = defaultdict(set)
    for s in samples:
        by_sub[s["meta"]["subdataset"]].add(s["meta"]["participant"])

    assign = {}
    if mode == "participant":
        for sub in sorted(by_sub):
            tr, va, te = _split_participants(list(by_sub[sub]), [1 - val_fraction - test_fraction,
                                                                 val_fraction, test_fraction], rng)
            assign.update({p: "train" for p in tr}, **{p: "val" for p in va}, **{p: "test" for p in te})
    elif mode == "subdataset":
        unknown = set(test_subdatasets) - set(by_sub)
        if unknown:
            raise ValueError(f"test_subdatasets {sorted(unknown)} not in data (have {sorted(by_sub)})")
        for sub in sorted(by_sub):
            if sub in test_subdatasets:
                assign.update({p: "test" for p in by_sub[sub]})
            else:
                tr, va = _split_participants(list(by_sub[sub]), [1 - val_fraction, val_fraction], rng)
                assign.update({p: "train" for p in tr}, **{p: "val" for p in va})
    else:
        raise ValueError(f"split mode must be 'participant' or 'subdataset', got {mode!r}")

    split = {"train": [], "val": [], "test": []}
    for s in samples:
        split[assign[s["meta"]["participant"]]].append(s["name"])
    return split


def split_summary(samples, split):
    """Small table of clips / participants per split and sub-dataset (for printing)."""
    meta = {s["name"]: s["meta"] for s in samples}
    lines = []
    for k in ("train", "val", "test"):
        subs = defaultdict(set)
        for n in split[k]:
            subs[meta[n]["subdataset"]].add(meta[n]["participant"])
        per = ", ".join(f"{s}:{len(p)}" for s, p in sorted(subs.items()))
        lines.append(f"  {k:<5} {len(split[k]):>5} clips | participants per sub-dataset: {per}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- normalisation
def compute_stats(train_samples):
    """Normalisation statistics from the TRAINING split only.

    EMG: per-channel mean/std over clips where that channel was recorded.
    Motion: per-dim mean; std shared within each feature block (as HumanML3D does),
            both over clips where that joint was measured (zero-filled joints excluded).
    """
    s1 = np.zeros(N_EMG, np.float64)
    s2 = np.zeros(N_EMG, np.float64)
    cnt = np.zeros(N_EMG, np.float64)
    m1 = np.zeros(MOTION_DIM, np.float64)
    m2 = np.zeros(MOTION_DIM, np.float64)
    mcnt = np.zeros(MOTION_DIM, np.float64)
    for s in train_samples:
        e = s["emg"].reshape(-1, N_EMG).astype(np.float64)
        w = s["emg_mask"].astype(np.float64)
        s1 += e.sum(0) * w
        s2 += (e ** 2).sum(0) * w
        cnt += e.shape[0] * w
        fm = feature_mask_from_joint_mask(torch.from_numpy(s["joint_mask"])).numpy().astype(np.float64)
        mo = s["motion"].astype(np.float64)
        m1 += mo.sum(0) * fm
        m2 += (mo ** 2).sum(0) * fm
        mcnt += mo.shape[0] * fm

    emg_mean = np.divide(s1, cnt, out=np.zeros_like(s1), where=cnt > 0)
    emg_var = np.divide(s2, cnt, out=np.ones_like(s2), where=cnt > 0) - emg_mean ** 2
    emg_std = np.sqrt(np.maximum(emg_var, 1e-8))
    emg_std[cnt == 0] = 1.0

    mean = np.divide(m1, mcnt, out=np.zeros_like(m1), where=mcnt > 0)
    var = np.maximum(np.divide(m2, mcnt, out=np.zeros_like(m2), where=mcnt > 0) - mean ** 2, 0)
    std = np.sqrt(var)
    for blk in FEATURE_BLOCKS:          # HumanML3D-style block-shared std
        valid = mcnt[blk] > 0
        std[blk] = std[blk][valid].mean() if valid.any() else 1.0
    std = np.maximum(std, 1e-4)
    return {"emg_mean": emg_mean.astype(np.float32), "emg_std": emg_std.astype(np.float32),
            "motion_mean": mean.astype(np.float32), "motion_std": std.astype(np.float32)}


def save_stats(stats, path):
    np.savez(path, **stats)


def load_stats(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def emg_features(sample, stats):
    """Model input [T, 5*20 + 20]: normalised EMG (unrecorded channels = 0) + channel mask."""
    e = (sample["emg"] - stats["emg_mean"]) / stats["emg_std"]
    e = e * sample["emg_mask"]                                  # unrecorded channels -> 0
    T = e.shape[0]
    mask = np.broadcast_to(sample["emg_mask"].astype(np.float32), (T, N_EMG))
    return np.concatenate([e.reshape(T, -1), mask], axis=1).astype(np.float32)


def input_dim():
    return EMG_PER_FRAME * N_EMG + N_EMG


def normalise_motion(motion, stats):
    return ((motion - stats["motion_mean"]) / stats["motion_std"]).astype(np.float32)


def denormalise_motion(motion, stats):
    """Works for numpy arrays and torch tensors."""
    if torch.is_tensor(motion):
        mean = torch.as_tensor(stats["motion_mean"], device=motion.device, dtype=motion.dtype)
        std = torch.as_tensor(stats["motion_std"], device=motion.device, dtype=motion.dtype)
        return motion * std + mean
    return motion * stats["motion_std"] + stats["motion_mean"]


# --------------------------------------------------------------------------- datasets
class WindowDataset(Dataset):
    """Fixed-length windows of (EMG features, normalised motion).

    random=True  (training): every clip contributes ceil(T / window) random windows per epoch.
    random=False (validation): every clip is tiled into consecutive windows (deterministic).
    Clips (or tails) shorter than the window are zero-padded; `valid` marks real frames.
    """

    def __init__(self, samples, stats, window=40, random=True):
        self.window = window
        self.random = random
        self.x = [emg_features(s, stats) for s in samples]
        self.y = [normalise_motion(s["motion"], stats) for s in samples]
        self.fmask = [feature_mask_from_joint_mask(torch.from_numpy(s["joint_mask"])).numpy()
                      for s in samples]
        self.index = []
        for i, y in enumerate(self.y):
            T = len(y)
            if random:
                self.index += [(i, None)] * max(1, math.ceil(T / window))
            else:
                self.index += [(i, st) for st in range(0, T, window)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, start = self.index[k]
        x, y = self.x[i], self.y[i]
        T, W = len(y), self.window
        if start is None:
            start = np.random.randint(0, T - W + 1) if T > W else 0
        end = min(start + W, T)
        n = end - start
        xw = np.zeros((W, x.shape[1]), np.float32)
        yw = np.zeros((W, y.shape[1]), np.float32)
        xw[:n], yw[:n] = x[start:end], y[start:end]
        valid = np.zeros(W, bool)
        valid[:n] = True
        return {"x": torch.from_numpy(xw), "y": torch.from_numpy(yw),
                "valid": torch.from_numpy(valid), "fmask": torch.from_numpy(self.fmask[i])}


def save_split(split, path):
    with open(path, "w") as f:
        json.dump(split, f, indent=1)


def load_split(path):
    with open(path) as f:
        return json.load(f)
