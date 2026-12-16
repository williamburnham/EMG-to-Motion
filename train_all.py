"""Train several models one after another, then compare their test results.

    python train_all.py                              # every registered model, settings from config.json
    python train_all.py --models cnn gru             # a subset
    python train_all.py --config my_config.json --name long_run

Each model runs as a normal `train.py` run (own run directory, checkpoints, plots and
test evaluation). All runs of one call share a tag, `all_<date>_<time>` by default.
A failed model is reported and the next one starts. At the end a comparison table is
printed and written to `<output_dir>/comparison_<tag>.csv`.
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time

from models import MODELS
from utils.common import PROJECT_DIR, load_json, resolve_path


def summary_row(model, run_dir, status, minutes):
    row = {"model": model, "status": status, "minutes": round(minutes, 1),
           "run_dir": os.path.relpath(run_dir, PROJECT_DIR) if run_dir else ""}
    path = os.path.join(run_dir, "eval_test_best", "metrics.json") if run_dir else ""
    if path and os.path.isfile(path):
        with open(path) as f:
            s = json.load(f)["overall"]
        row.update({
            "mpjpe_mm": s["mpjpe_mm"]["mean"],
            "global_mpjpe_mm": s["global_mpjpe_mm"]["mean"],
            "root_traj_mm": s["root_traj_mm"]["mean"],
            "angle_mae_deg": s["angle_deg"]["all"]["mean"],
            "angle_std_deg": s["angle_deg"]["all"]["std"],
            "ang_vel_mae_deg_s": s["ang_vel_deg_s"]["all"]["mean"],
            "ang_acc_mae_deg_s2": s["ang_acc_deg_s2"]["all"]["mean"],
            "contact_f1": s["contact"]["all"]["f1"],
            "contact_accuracy": s["contact"]["all"]["accuracy"],
            "gt_contact_rate": s["contact"]["all"]["gt_contact_rate"],
        })
    return row


def main():
    ap = argparse.ArgumentParser(description="Train several EMG-to-motion models sequentially")
    ap.add_argument("--config", default=os.path.join(PROJECT_DIR, "config.json"))
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS),
                    help=f"models to train (default: all = {' '.join(MODELS)})")
    ap.add_argument("--name", help="tag shared by all runs (default: all_<date>_<time>)")
    args = ap.parse_args()

    tag = args.name or f"all_{time.strftime('%Y-%m-%d_%H-%M-%S')}"
    out_dir = resolve_path(load_json(args.config)["output_dir"])
    rows = []
    for i, model in enumerate(args.models, 1):
        print(f"\n{'=' * 80}\n[{i}/{len(args.models)}] {model}\n{'=' * 80}", flush=True)
        t0 = time.time()
        cmd = [sys.executable, os.path.join(PROJECT_DIR, "train.py"),
               "--config", args.config, "--model", model, "--name", tag]
        try:
            code = subprocess.call(cmd, cwd=PROJECT_DIR)
        except KeyboardInterrupt:
            print("\nInterrupted: stopping (finished runs are kept).")
            code = "interrupted"
        runs = sorted(glob.glob(os.path.join(out_dir, f"{model}_*_{tag}")))
        status = "ok" if code == 0 else f"failed ({code})"
        rows.append(summary_row(model, runs[-1] if runs else None, status, (time.time() - t0) / 60))
        if code == "interrupted":
            break
        if code != 0:
            print(f"!! {model} {status}; continuing with the next model", flush=True)

    # ------------------------------------------------------------------ comparison
    fields = list(dict.fromkeys(k for r in rows for k in r))
    path = os.path.join(out_dir, f"comparison_{tag}.csv")
    os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)

    cols = [("model", "model", "{}"), ("status", "status", "{}"), ("minutes", "min", "{:.1f}"),
            ("mpjpe_mm", "MPJPE mm", "{:.1f}"), ("global_mpjpe_mm", "global mm", "{:.0f}"),
            ("angle_mae_deg", "angle °", "{:.2f}"), ("angle_std_deg", "± std", "{:.2f}"),
            ("ang_vel_mae_deg_s", "vel °/s", "{:.1f}"), ("ang_acc_mae_deg_s2", "acc °/s²", "{:.0f}"),
            ("contact_f1", "contact F1", "{:.3f}")]
    print(f"\n{'=' * 80}\nTest results (overall, best checkpoint of each run)\n")
    print("".join(f"{h:>12}" for _, h, _ in cols))
    for r in rows:
        print("".join(f"{(fmt.format(r[k]) if k in r else '-'):>12}" for k, _, fmt in cols))
    print(f"\nComparison written to {path}")


if __name__ == "__main__":
    main()
