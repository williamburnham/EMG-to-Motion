"""Generate motion from EMG with a trained model: save it, animate it, compare it to the truth.

    python sample.py --run runs/<run>                          # 3 random test clips
    python sample.py --run runs/<run> --n 10 --seed 1          # 10 other random test clips
    python sample.py --run runs/<run> --clips 10KS-Strk-GaitGr-0006-0101 50ST-Strk-GaitGr-0003-0200
    python sample.py --run runs/<run> --split val --view global --format gif
    python sample.py --run runs/<run> --emg my_recording.npy   # your own EMG, no ground truth

For every clip, written to runs/<run>/samples_<checkpoint>/ (or --out):
    new_joint_vecs/<name>.npy   predicted 263-dim HumanML3D motion (de-normalised, contacts 0/1)
    new_joints/<name>.npy       predicted global joint positions [T, 22, 3] (metres)
    <name>.mp4                  skeleton animation (prediction over ground truth) + angle traces
    <name>_angles.png           predicted vs true hip / knee / ankle angles (dataset clips only)

The new_joints files use the dataset's layout, so ElMo3D's viewer can open them too:
    python visualise_tool.py runs/<run>/samples_best/new_joints/<name>.npy

External EMG (--emg) must be preprocessed like the dataset: processed envelope in microvolts,
[20, N] channels-first at 100 Hz, in the ElMo3D channel order (README §5.1), with all-zero
rows for channels that were not recorded.
"""
import argparse
import os
import random

import numpy as np
import torch
from tqdm import tqdm

from models import build_model
from utils.checkpoint_utils import load_checkpoint, resolve_checkpoint
from utils.common import get_device, load_json, resolve_path, seed_everything
from utils.data_utils import emg_features, emg_to_frames, input_dim, load_sample, load_split, load_stats
from utils.evaluation import predict_clip
from utils.metrics import clip_errors, contact_summary
from utils.motion_utils import (EMG_HZ, MOTION_DIM, joint_angles, local_joints, output_to_motion,
                                recover_joints)
from utils.plot_utils import animate_sample, plot_angle_traces


def load_external_emg(path):
    """A user EMG file (.npy [20, N], or .npz with 'emg' and 'fs') -> sample dict without motion."""
    if path.endswith(".npz"):
        with np.load(path) as z:
            emg, fs = z["emg"], float(z["fs"]) if "fs" in z.files else EMG_HZ
        if fs != EMG_HZ:
            raise ValueError(f"{path}: EMG must be the processed 100 Hz envelope (fs={fs})")
    else:
        emg = np.load(path)
    frames, mask = emg_to_frames(emg)
    if len(frames) == 0:
        raise ValueError(f"{path}: fewer than 5 EMG samples")
    name = os.path.splitext(os.path.basename(path))[0]
    return {"name": name, "emg": frames, "emg_mask": mask, "motion": None, "joint_mask": None}


def standing_joints(motion):
    """Pose-only joints with the pelvis kept at its true height (for the 'local' view)."""
    j = local_joints(motion)
    return j + torch.stack([torch.zeros_like(motion[:, 3]), motion[:, 3],
                            torch.zeros_like(motion[:, 3])], -1)[:, None, :]


def main():
    ap = argparse.ArgumentParser(description="Generate and visualise motion from EMG with a trained run")
    ap.add_argument("--run", required=True, help="run directory created by train.py")
    ap.add_argument("--checkpoint", default="best", help="best | last | epoch_XXXX | path to .pt")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--clips", nargs="+", help="dataset clip names to generate")
    src.add_argument("--emg", nargs="+", help="external EMG files ([20, N] .npy at 100 Hz)")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"],
                    help="split to pick random clips from (when --clips/--emg are not given)")
    ap.add_argument("--n", type=int, default=3, help="number of random clips")
    ap.add_argument("--seed", type=int, default=0, help="seed for picking random clips")
    ap.add_argument("--include_mirrored", action="store_true", help="allow mirrored (M...) clips")
    ap.add_argument("--view", default="local", choices=["local", "global"],
                    help="local: pose in place (pelvis fixed); global: integrated trajectory")
    ap.add_argument("--format", default="mp4", choices=["mp4", "gif"])
    ap.add_argument("--no_video", action="store_true", help="only save motion files and plots")
    ap.add_argument("--out", help="output directory (default: <run>/samples_<checkpoint>)")
    ap.add_argument("--data_dir", help="override the dataset location stored in the run")
    ap.add_argument("--device", help="override device (auto, cpu, cuda)")
    args = ap.parse_args()

    cfg = load_json(os.path.join(args.run, "config.json"))
    mcfg = load_json(os.path.join(args.run, "model_config.json"))
    seed_everything(cfg["seed"])
    device = get_device(args.device or cfg["device"])
    stats = load_stats(os.path.join(args.run, "norm_stats.npz"))
    split = load_split(os.path.join(args.run, "split.json"))
    data_dir = resolve_path(args.data_dir or cfg["data_dir"])
    window = cfg["window_frames"]

    # ------------------------------------------------------------------ what to generate
    if args.emg:
        samples = [load_external_emg(p) for p in args.emg]
    else:
        if args.clips:
            names = [os.path.splitext(os.path.basename(c))[0] for c in args.clips]
        else:
            pool = [n for n in split[args.split] if args.include_mirrored or not n.startswith("M")]
            names = sorted(random.Random(args.seed).sample(pool, min(args.n, len(pool))))
        missing = [n for n in names if not os.path.isfile(os.path.join(data_dir, "emg", n + ".npy"))]
        if missing:
            raise SystemExit(f"No paired EMG/motion for: {', '.join(missing)} (in {data_dir})")
        samples = [load_sample(data_dir, n) for n in names]
    where = {n: k for k, v in split.items() for n in v}

    # ------------------------------------------------------------------ model
    model = build_model(cfg["model"], input_dim(), MOTION_DIM, mcfg["model"]).to(device)
    ckpt = resolve_checkpoint(args.run, args.checkpoint)
    st = load_checkpoint(ckpt, model, map_location=device)
    model.eval()
    tag = os.path.splitext(os.path.basename(ckpt))[0]
    out = args.out or os.path.join(args.run, f"samples_{tag}")
    for sub in ("new_joint_vecs", "new_joints"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    print(f"{cfg['model']} ({tag}, epoch {st.get('epoch')}) -> {out}")

    # ------------------------------------------------------------------ generate
    rows = []
    for s in samples:
        name = s["name"]
        x = emg_features(s, stats)
        pred = output_to_motion(predict_clip(model, x, window, device),
                                stats["motion_mean"], stats["motion_std"]).double().cpu()
        pred_global = recover_joints(pred)
        np.save(os.path.join(out, "new_joint_vecs", name + ".npy"), pred.numpy().astype(np.float32))
        np.save(os.path.join(out, "new_joints", name + ".npy"), pred_global.numpy().astype(np.float32))

        ang_pred = joint_angles(local_joints(pred)).numpy()
        gt = ang_gt = gt_joints = None
        row = {"name": name, "split": where.get(name, "external" if args.emg else "-"), "frames": len(pred)}
        if s["motion"] is not None:
            gt = torch.from_numpy(s["motion"]).double()
            e = clip_errors(pred, gt, s["joint_mask"])
            ang_gt = e["angles_gt"]
            row.update(mpjpe=float(e["mpjpe_mm"].mean()), angle=float(e["angle_deg"].mean()),
                       f1=contact_summary([e])["all"]["f1"])
            plot_angle_traces(ang_pred, ang_gt, f"{name}  (angle MAE {row['angle']:.1f}°)",
                              os.path.join(out, f"{name}_angles.png"))
        rows.append(row)

        if not args.no_video:
            if args.view == "global":
                pj, gj = pred_global, (recover_joints(gt) if gt is not None else None)
            else:
                pj, gj = standing_joints(pred), (standing_joints(gt) if gt is not None else None)
            title = f"{cfg['model']}: {name}" + (f"  [{row['split']}]" if row["split"] != "-" else "")
            bar = tqdm(total=len(pred), desc=f"render {name}", unit="frame", leave=False, dynamic_ncols=True)
            animate_sample(os.path.join(out, f"{name}.{args.format}"), pj.numpy(), title,
                           gt_joints=None if gj is None else gj.numpy(),
                           gt_joint_mask=s["joint_mask"], angles_pred=ang_pred, angles_gt=ang_gt,
                           view=args.view, progress=lambda i, n: bar.update(1))
            bar.close()

    # ------------------------------------------------------------------ summary
    print(f"\n{'clip':<32}{'split':>9}{'frames':>8}{'MPJPE mm':>10}{'angle °':>9}{'contact F1':>12}")
    for r in rows:
        nums = (f"{r['mpjpe']:>10.1f}{r['angle']:>9.2f}{r['f1']:>12.3f}" if "mpjpe" in r
                else f"{'-':>10}{'-':>9}{'-':>12}")
        print(f"{r['name']:<32}{r['split']:>9}{r['frames']:>8}{nums}")
    if any(r["split"] == "train" for r in rows):
        print("\nNote: clips marked 'train' were seen during training; their errors are optimistic.")
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
