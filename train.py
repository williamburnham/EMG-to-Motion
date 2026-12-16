"""Train an EMG-to-motion model.

    python train.py                                  # everything from config.json
    python train.py --model lstm                     # override the model
    python train.py --model_config model_configs/my_transformer.json
    python train.py --resume runs/transformer_2026-12-16_18-00-00
"""
import argparse
import csv
import os
import shutil
import time
from collections import defaultdict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm, trange

from models import build_model, count_parameters
from utils.checkpoint_utils import load_checkpoint, save_checkpoint
from utils.common import (PROJECT_DIR, get_device, load_configs, load_json, resolve_path,
                          save_json, seed_everything)
from utils.data_utils import (WindowDataset, compute_stats, input_dim, load_dataset, load_split,
                              load_stats, make_split, save_split, save_stats, split_summary)
from utils.evaluation import evaluate_and_report
from utils.losses import MotionLoss
from utils.motion_utils import MOTION_DIM
from utils.plot_utils import plot_losses

LOSS_KEYS = ["total", "rec", "vel", "foot", "contact"]


def run_epoch(model, loader, loss_fn, device, optimizer=None, scaler=None, amp=False,
              grad_clip=None, desc=""):
    """One pass over `loader`; trains if an optimizer is given. Returns mean losses."""
    train = optimizer is not None
    model.train(train)
    sums, n = defaultdict(float), 0
    bar = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True, unit="batch")
    with torch.set_grad_enabled(train):
        for b in bar:
            x, y = b["x"].to(device, non_blocking=True), b["y"].to(device, non_blocking=True)
            valid, fmask = b["valid"].to(device), b["fmask"].to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                pred = model(x, valid)
            loss, parts = loss_fn(pred, y, valid, fmask)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                if grad_clip:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            bs = x.shape[0]
            n += bs
            sums["total"] += loss.item() * bs
            for k, v in parts.items():
                sums[k] += v.item() * bs
            bar.set_postfix(loss=f"{sums['total'] / n:.4f}")
    return {k: sums[k] / max(n, 1) for k in LOSS_KEYS}


def main():
    ap = argparse.ArgumentParser(description="Train an EMG-to-motion model")
    ap.add_argument("--config", default=os.path.join(PROJECT_DIR, "config.json"))
    ap.add_argument("--model", help="override 'model' in config.json (cnn, lstm, gru, transformer)")
    ap.add_argument("--model_config", help="override the model settings file")
    ap.add_argument("--name", help="optional suffix for the run directory name")
    ap.add_argument("--resume", help="run directory to continue from its last.pt")
    args = ap.parse_args()

    # ------------------------------------------------------------------ configuration
    if args.resume:
        run_dir = args.resume
        cfg = load_json(os.path.join(run_dir, "config.json"))
        mcfg = load_json(os.path.join(run_dir, "model_config.json"))
    else:
        cfg, mcfg = load_configs(args.config, args.model, args.model_config)
        stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        run_name = f"{cfg['model']}_{stamp}" + (f"_{args.name}" if args.name else "")
        run_dir = os.path.join(resolve_path(cfg["output_dir"]), run_name)
        os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
        save_json(cfg, os.path.join(run_dir, "config.json"))
        shutil.copy(cfg["model_config"], os.path.join(run_dir, "model_config.json"))

    seed_everything(cfg["seed"])
    device = get_device(cfg["device"])
    amp = bool(cfg["mixed_precision"]) and device.type == "cuda"
    window = cfg["window_frames"]
    log_path = os.path.join(run_dir, "train.log")

    def log(msg):
        tqdm.write(msg)
        with open(log_path, "a") as f:
            f.write(msg + "\n")

    log(f"Run directory: {run_dir}")
    log(f"Model: {cfg['model']}  |  settings: {cfg['model_config']}  |  device: {device}  |  AMP: {amp}")

    # ------------------------------------------------------------------ data
    data_dir = resolve_path(cfg["data_dir"])
    samples = load_dataset(data_dir, use_mirrored=cfg["use_mirrored"])
    if args.resume:
        split = load_split(os.path.join(run_dir, "split.json"))
    else:
        sc = cfg["split"]
        split = make_split(samples, mode=sc["mode"], seed=cfg["seed"],
                           test_subdatasets=sc.get("test_subdatasets", []),
                           val_fraction=sc.get("val_fraction", 0.15),
                           test_fraction=sc.get("test_fraction", 0.15))
        save_split(split, os.path.join(run_dir, "split.json"))
    log(f"Split ({cfg['split']['mode']}):\n" + split_summary(samples, split))

    by_name = {s["name"]: s for s in samples}
    train_s, val_s, test_s = ([by_name[n] for n in split[k]] for k in ("train", "val", "test"))
    stats_path = os.path.join(run_dir, "norm_stats.npz")
    if args.resume:
        stats = load_stats(stats_path)
    else:
        stats = compute_stats(train_s)
        save_stats(stats, stats_path)

    train_ds = WindowDataset(train_s, stats, window, random=True)
    val_ds = WindowDataset(val_s, stats, window, random=False)
    pin = device.type == "cuda"
    train_dl = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True,
                          pin_memory=pin)
    val_dl = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, pin_memory=pin)
    log(f"Windows of {window} frames: {len(train_ds)} train / {len(val_ds)} val per epoch")

    # ------------------------------------------------------------------ model & optimisation
    model = build_model(cfg["model"], input_dim(), MOTION_DIM, mcfg["model"]).to(device)
    log(f"Parameters: {count_parameters(model):,}")
    oc = mcfg["optim"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=oc["lr"], weight_decay=oc.get("weight_decay", 0.0))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=oc.get("scheduler_factor", 0.5),
        patience=oc.get("scheduler_patience", 10))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    lc = cfg["loss"]
    loss_fn = MotionLoss(stats["motion_mean"], stats["motion_std"], lc["lambda_vel"],
                         lc["lambda_foot"], lc.get("lambda_contact", 1.0)).to(device)

    start_epoch, best_val, bad_epochs, history = 1, float("inf"), 0, []
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    if args.resume:
        st = load_checkpoint(os.path.join(ckpt_dir, "last.pt"), model, optimizer, scheduler, scaler,
                             map_location=device)
        start_epoch, best_val = st["epoch"] + 1, st["best_val"]
        bad_epochs, history = st["bad_epochs"], st["history"]
        log(f"Resumed at epoch {start_epoch} (best val {best_val:.4f})")

    # ------------------------------------------------------------------ training loop
    epochs, patience = cfg["epochs"], cfg["early_stopping_patience"]
    bar = trange(start_epoch, epochs + 1, desc=f"{cfg['model']}", unit="epoch", dynamic_ncols=True,
                 initial=start_epoch - 1, total=epochs)
    for epoch in bar:
        t0 = time.time()
        tr = run_epoch(model, train_dl, loss_fn, device, optimizer, scaler, amp, oc.get("grad_clip"),
                       desc=f"  train {epoch}")
        va = run_epoch(model, val_dl, loss_fn, device, amp=amp, desc=f"  val   {epoch}")
        scheduler.step(va["total"])
        lr = optimizer.param_groups[0]["lr"]
        rec = {"epoch": epoch, "lr": lr, "time_s": round(time.time() - t0, 2),
               **{f"train_{k}": v for k, v in tr.items()}, **{f"val_{k}": v for k, v in va.items()}}
        history.append(rec)

        improved = va["total"] < best_val
        if improved:
            best_val, bad_epochs = va["total"], 0
            save_checkpoint(os.path.join(ckpt_dir, "best.pt"), model, epoch=epoch, val_loss=best_val,
                            model_name=cfg["model"])
        else:
            bad_epochs += 1
        extra = dict(epoch=epoch, best_val=best_val, bad_epochs=bad_epochs, history=history,
                     model_name=cfg["model"])
        save_checkpoint(os.path.join(ckpt_dir, "last.pt"), model, optimizer, scheduler, scaler, **extra)
        if cfg["checkpoint_every"] and epoch % cfg["checkpoint_every"] == 0:
            save_checkpoint(os.path.join(ckpt_dir, f"epoch_{epoch:04d}.pt"), model, optimizer, scheduler,
                            scaler, **extra)

        with open(os.path.join(run_dir, "history.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            wr.writeheader()
            wr.writerows(history)
        plot_losses(history, os.path.join(run_dir, "loss.png"))

        bar.set_postfix(train=f"{tr['total']:.4f}", val=f"{va['total']:.4f}", best=f"{best_val:.4f}",
                        lr=f"{lr:.1e}")
        log(f"epoch {epoch:4d} | train {tr['total']:.4f} (rec {tr['rec']:.4f} vel {tr['vel']:.4f} "
            f"foot {tr['foot']:.4f} contact {tr['contact']:.4f}) | val {va['total']:.4f} | lr {lr:.1e} | {rec['time_s']:.1f}s"
            + ("  * best" if improved else ""))
        if bad_epochs >= patience:
            log(f"Early stopping: no val improvement for {patience} epochs")
            break
    bar.close()

    # ------------------------------------------------------------------ test evaluation (best model)
    st = load_checkpoint(os.path.join(ckpt_dir, "best.pt"), model, map_location=device)
    log(f"Evaluating best model (epoch {st['epoch']}) on {len(test_s)} test clips")
    text = evaluate_and_report(model, test_s, stats, window, device,
                               os.path.join(run_dir, "eval_test_best"))
    log("\n" + text)


if __name__ == "__main__":
    main()
