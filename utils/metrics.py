"""Evaluation metrics (see README, 'Evaluation metrics').

Per clip, from de-normalised predicted and ground-truth 263-dim motion:
  mpjpe_mm         pelvis-centred joint position error in the body's facing frame (pose only),
                   averaged over measured non-root joints
  global_mpjpe_mm  joint error after integrating the root trajectory (pose + trajectory)
  root_traj_mm     error of the integrated root (pelvis) position
  angle_deg        |error| of hip / knee / ankle sagittal flexion angles
  ang_vel_deg_s    |error| of their angular velocities   (first difference x 20 fps)
  ang_acc_deg_s2   |error| of their angular accelerations (second difference x 20^2)
  contact          foot-contact classification (accuracy, precision, recall, F1) per foot joint

Aggregation pools all frames of a group (overall, per class, per sub-dataset) and
reports mean and standard deviation of the absolute per-frame errors. Contact scores are
computed from the pooled confusion counts.
"""
from collections import defaultdict

import numpy as np
import torch

from .motion_utils import (ANGLE_NAMES, CONTACT, FPS, joint_angles, local_joints, recover_joints,
                           recover_root)

CLASS_NAMES = {"Hlth": "healthy", "Strk": "stroke", "SpPa": "spastic paraplegia"}
POSITION_METRICS = ["mpjpe_mm", "global_mpjpe_mm", "root_traj_mm"]
ANGLE_METRICS = ["angle_deg", "ang_vel_deg_s", "ang_acc_deg_s2"]
CONTACT_NAMES = ["ankle_L", "foot_L", "ankle_R", "foot_R"]


@torch.no_grad()
def clip_errors(pred, gt, joint_mask):
    """pred, gt: de-normalised [T,263] tensors (binary contacts); joint_mask [22] bool."""
    pred, gt = pred.double(), gt.double()
    jm = torch.as_tensor(joint_mask, dtype=torch.bool, device=pred.device)
    jm_nonroot = jm.clone()
    jm_nonroot[0] = False

    lp, lg = local_joints(pred), local_joints(gt)
    mpjpe = (lp - lg).norm(dim=-1)[:, jm_nonroot].mean(-1) * 1000

    gp, gg = recover_joints(pred), recover_joints(gt)
    gmpjpe = (gp - gg).norm(dim=-1)[:, jm].mean(-1) * 1000
    root = (recover_root(pred)[1] - recover_root(gt)[1]).norm(dim=-1) * 1000

    ap, ag = joint_angles(lp), joint_angles(lg)
    dang = ap - ag
    dang = torch.rad2deg(torch.atan2(torch.sin(torch.deg2rad(dang)), torch.cos(torch.deg2rad(dang))))
    vp, vg = torch.diff(ap, dim=0) * FPS, torch.diff(ag, dim=0) * FPS
    accp, accg = torch.diff(ap, n=2, dim=0) * FPS ** 2, torch.diff(ag, n=2, dim=0) * FPS ** 2
    return {
        "mpjpe_mm": mpjpe.cpu().numpy(),
        "global_mpjpe_mm": gmpjpe.cpu().numpy(),
        "root_traj_mm": root.cpu().numpy(),
        "angle_deg": dang.abs().cpu().numpy(),            # [T, 6]
        "ang_vel_deg_s": (vp - vg).abs().cpu().numpy(),   # [T-1, 6]
        "ang_acc_deg_s2": (accp - accg).abs().cpu().numpy(),
        "contact_pred": (pred[:, CONTACT] > 0.5).cpu().numpy(),   # [T, 4] bool
        "contact_gt": (gt[:, CONTACT] > 0.5).cpu().numpy(),
        "angles_pred": ap.cpu().numpy(),
        "angles_gt": ag.cpu().numpy(),
    }


def _ms(x):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return {"mean": float("nan"), "std": float("nan")}
    return {"mean": float(x.mean()), "std": float(x.std())}


def _contact_scores(pred, gt):
    """Accuracy / precision / recall / F1 from boolean arrays.

    gt_contact_rate = fraction of frames labelled contact = accuracy of always predicting
    'contact'. Compare accuracy against it: contact frames dominate slow (e.g. stroke) gait.
    """
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    tn = int((~pred & ~gt).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
    acc = (tp + tn) / max(tp + fp + fn + tn, 1)
    rate = (tp + fn) / max(tp + fp + fn + tn, 1)
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "gt_contact_rate": rate}


def contact_summary(errs):
    pred = np.concatenate([e["contact_pred"] for e in errs])
    gt = np.concatenate([e["contact_gt"] for e in errs])
    out = {n: _contact_scores(pred[:, i], gt[:, i]) for i, n in enumerate(CONTACT_NAMES)}
    out["all"] = _contact_scores(pred.reshape(-1), gt.reshape(-1))
    return out


def _summarise(errs):
    out = {"n_clips": len(errs), "n_frames": int(sum(len(e["mpjpe_mm"]) for e in errs))}
    for k in POSITION_METRICS:
        out[k] = _ms(np.concatenate([e[k] for e in errs]))
    for k in ANGLE_METRICS:
        arr = [e[k] for e in errs if len(e[k])]
        arr = np.concatenate(arr) if arr else np.zeros((0, len(ANGLE_NAMES)))
        out[k] = {n: _ms(arr[:, i]) for i, n in enumerate(ANGLE_NAMES)}
        out[k]["all"] = _ms(arr.reshape(-1))
    out["contact"] = contact_summary(errs)
    return out


def aggregate(metas, errs):
    """Group per-clip errors into overall / by class / by sub-dataset summaries."""
    groups = {"overall": {"all": list(range(len(errs)))}, "by_class": defaultdict(list),
              "by_subdataset": defaultdict(list)}
    for i, m in enumerate(metas):
        groups["by_class"][CLASS_NAMES.get(m["cls"], m["cls"])].append(i)
        groups["by_subdataset"][m["subdataset"]].append(i)
    out = {}
    for g, members in groups.items():
        out[g] = {k: _summarise([errs[i] for i in idx]) for k, idx in sorted(members.items())}
    out["overall"] = out["overall"]["all"]
    return out


def per_clip_rows(metas, errs):
    """One row per clip with mean errors (for a CSV)."""
    rows = []
    for m, e in zip(metas, errs):
        row = {"name": m["name"], "subdataset": m["subdataset"], "class": m["cls"],
               "mirrored": int(m["mirrored"]), "frames": len(e["mpjpe_mm"])}
        for k in POSITION_METRICS:
            row[k] = float(np.mean(e[k]))
        for k in ANGLE_METRICS:
            row[k] = float(np.mean(e[k])) if len(e[k]) else float("nan")
        c = _contact_scores(e["contact_pred"].reshape(-1), e["contact_gt"].reshape(-1))
        row["contact_accuracy"], row["contact_f1"] = c["accuracy"], c["f1"]
        rows.append(row)
    return rows


def format_summary(summary):
    """Human-readable text table of a summary from aggregate()."""
    def f(d):
        return f"{d['mean']:8.2f} ± {d['std']:<8.2f}"

    def block(title, s):
        lines = [f"{title}  ({s['n_clips']} clips, {s['n_frames']} frames)"]
        lines.append(f"  MPJPE (pose, pelvis-centred)  [mm]  {f(s['mpjpe_mm'])}")
        lines.append(f"  MPJPE (global)                [mm]  {f(s['global_mpjpe_mm'])}")
        lines.append(f"  Root trajectory               [mm]  {f(s['root_traj_mm'])}")
        hdr = "".join(f"{n:>20}" for n in ANGLE_NAMES + ["all"])
        lines.append(f"  {'':32}{hdr}")
        for k, lab in [("angle_deg", "Angle MAE [deg]"), ("ang_vel_deg_s", "Ang. vel MAE [deg/s]"),
                       ("ang_acc_deg_s2", "Ang. acc MAE [deg/s^2]")]:
            lines.append(f"  {lab:32}" + "".join(f"{s[k][n]['mean']:>10.2f} ±{s[k][n]['std']:>8.2f}"
                                                 for n in ANGLE_NAMES + ["all"]))
        hdr = "".join(f"{n:>12}" for n in CONTACT_NAMES + ["all"])
        lines.append(f"  {'Foot contact':32}{hdr}")
        for k in ("accuracy", "precision", "recall", "f1", "gt_contact_rate"):
            lines.append(f"  {'  ' + k:32}" + "".join(f"{s['contact'][n][k]:>12.3f}"
                                                     for n in CONTACT_NAMES + ["all"]))
        return "\n".join(lines)

    parts = [block("OVERALL", summary["overall"])]
    for g in ("by_class", "by_subdataset"):
        for k, s in summary[g].items():
            parts.append(block(f"{g.replace('by_', '').upper()}: {k}", s))
    return "\n\n".join(parts)
