"""Evaluate a trained run on its test (or val / train) split.

    python evaluate.py --run runs/transformer_2026-12-16_18-00-00
    python evaluate.py --run runs/... --checkpoint epoch_0100 --split val --save_predictions
"""
import argparse
import os

from models import build_model
from utils.checkpoint_utils import load_checkpoint, resolve_checkpoint
from utils.common import get_device, load_json, resolve_path, seed_everything
from utils.data_utils import input_dim, load_dataset, load_split, load_stats
from utils.evaluation import evaluate_and_report
from utils.motion_utils import MOTION_DIM


def main():
    ap = argparse.ArgumentParser(description="Evaluate a trained EMG-to-motion run")
    ap.add_argument("--run", required=True, help="run directory created by train.py")
    ap.add_argument("--checkpoint", default="best", help="best | last | epoch_XXXX | path to .pt")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--data_dir", help="override the dataset location stored in the run")
    ap.add_argument("--device", default=None, help="override device (auto, cpu, cuda)")
    ap.add_argument("--save_predictions", action="store_true",
                    help="also save de-normalised predicted 263-dim motion to predictions.npz")
    args = ap.parse_args()

    cfg = load_json(os.path.join(args.run, "config.json"))
    mcfg = load_json(os.path.join(args.run, "model_config.json"))
    seed_everything(cfg["seed"])
    device = get_device(args.device or cfg["device"])
    stats = load_stats(os.path.join(args.run, "norm_stats.npz"))
    names = load_split(os.path.join(args.run, "split.json"))[args.split]
    samples = load_dataset(resolve_path(args.data_dir or cfg["data_dir"]), names=names)

    model = build_model(cfg["model"], input_dim(), MOTION_DIM, mcfg["model"]).to(device)
    ckpt = resolve_checkpoint(args.run, args.checkpoint)
    st = load_checkpoint(ckpt, model, map_location=device)
    tag = os.path.splitext(os.path.basename(ckpt))[0]
    out_dir = os.path.join(args.run, f"eval_{args.split}_{tag}")
    print(f"Evaluating {cfg['model']} ({tag}, epoch {st.get('epoch')}) on {len(samples)} {args.split} clips")
    text = evaluate_and_report(model, samples, stats, cfg["window_frames"], device, out_dir,
                               save_predictions=args.save_predictions)
    print(text)
    print(f"\nResults written to {out_dir}")


if __name__ == "__main__":
    main()
