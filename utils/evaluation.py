"""Whole-clip inference (sliding windows) and test-set evaluation, shared by train.py / evaluate.py."""
import csv
import json
import os

import numpy as np
import torch
from tqdm import tqdm

from .data_utils import emg_features
from .metrics import aggregate, clip_errors, format_summary, per_clip_rows
from .motion_utils import output_to_motion


@torch.no_grad()
def predict_clip(model, x, window, device, hop=None):
    """Predict a whole clip with overlapping windows of the training length.

    x: [T, D] numpy EMG features. Windows of `window` frames with hop `window // 2`
    are predicted in one batch and blended with triangular weights, so every model
    (including the Transformer) only ever sees sequences of the length it was trained on.
    Returns the raw model output [T, 263] (normalised motion; contact dims are logits).
    """
    T = len(x)
    hop = hop or max(1, window // 2)
    starts = list(range(0, max(T - window, 0) + 1, hop))
    if starts[-1] + window < T:
        starts.append(T - window)
    xb = np.zeros((len(starts), window, x.shape[1]), np.float32)
    valid = np.zeros((len(starts), window), bool)
    for i, s in enumerate(starts):
        n = min(window, T - s)
        xb[i, :n] = x[s:s + n]
        valid[i, :n] = True
    xb = torch.from_numpy(xb).to(device)
    valid_t = torch.from_numpy(valid).to(device)
    out = model(xb, valid_t).float()

    w = torch.minimum(torch.arange(1, window + 1), torch.arange(window, 0, -1)).float().to(device)
    acc = torch.zeros(T, out.shape[-1], device=device)
    wsum = torch.zeros(T, 1, device=device)
    for i, s in enumerate(starts):
        n = min(window, T - s)
        acc[s:s + n] += out[i, :n] * w[:n, None]
        wsum[s:s + n] += w[:n, None]
    return acc / wsum


@torch.no_grad()
def evaluate_samples(model, samples, stats, window, device, desc="Evaluating"):
    """Run the model on whole clips; return (summary dict, metas, per-clip errors, predictions)."""
    model.eval()
    metas, errs, preds = [], [], {}
    for s in tqdm(samples, desc=desc, unit="clip", dynamic_ncols=True, leave=False):
        x = emg_features(s, stats)
        p = output_to_motion(predict_clip(model, x, window, device),
                             stats["motion_mean"], stats["motion_std"])
        g = torch.from_numpy(s["motion"]).to(device)
        errs.append(clip_errors(p, g, s["joint_mask"]))
        metas.append(s["meta"])
        preds[s["name"]] = p.cpu().numpy()
    return aggregate(metas, errs), metas, errs, preds


def write_results(out_dir, summary, metas, errs, preds=None, save_predictions=False):
    """metrics.json, metrics.txt, per_clip.csv (and optionally predictions.npz)."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=1)
    text = format_summary(summary)
    with open(os.path.join(out_dir, "metrics.txt"), "w") as f:
        f.write(text + "\n")
    rows = per_clip_rows(metas, errs)
    with open(os.path.join(out_dir, "per_clip.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    if save_predictions and preds:
        np.savez_compressed(os.path.join(out_dir, "predictions.npz"), **preds)
    return text


def _example_indices(metas, errs):
    """Per class: the (non-mirrored) clip with the median angle error -> typical examples."""
    out = []
    for cls in sorted({m["cls"] for m in metas}):
        idx = [i for i, m in enumerate(metas) if m["cls"] == cls and not m["mirrored"]] or \
              [i for i, m in enumerate(metas) if m["cls"] == cls]
        idx.sort(key=lambda i: float(np.mean(errs[i]["angle_deg"])))
        out.append(idx[len(idx) // 2])
    return out


def evaluate_and_report(model, samples, stats, window, device, out_dir, save_predictions=False):
    """Evaluate, write metrics files and plots to out_dir, return the text summary."""
    from .plot_utils import plot_angle_errors, plot_angle_traces

    summary, metas, errs, preds = evaluate_samples(model, samples, stats, window, device)
    text = write_results(out_dir, summary, metas, errs, preds, save_predictions)
    plot_angle_errors(summary, os.path.join(out_dir, "angle_errors.png"))
    for i in _example_indices(metas, errs):
        e = errs[i]
        plot_angle_traces(e["angles_pred"], e["angles_gt"],
                          f"{metas[i]['name']}  (angle MAE {np.mean(e['angle_deg']):.1f}°)",
                          os.path.join(out_dir, f"example_{metas[i]['name']}.png"))
    return text
