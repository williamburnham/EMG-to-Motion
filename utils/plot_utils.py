"""Plotting helpers (matplotlib, saved as PNG)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import numpy as np  # noqa: E402

from .motion_utils import ANGLE_NAMES, FPS  # noqa: E402

# Fixed categorical order: identity never depends on rank
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "legend.frameon": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titlecolor": TEXT, "axes.axisbelow": True,
})


def plot_losses(history, path):
    """history: list of per-epoch dicts with train_/val_ {total, rec, vel, foot, contact} and lr."""
    ep = [h["epoch"] for h in history]
    keys = [k for k in ["total", "rec", "vel", "foot", "contact"] if f"train_{k}" in history[0]]
    titles = {"total": "Total loss", "rec": "Reconstruction (L1)", "vel": "Velocity (L1)",
              "foot": "Foot skate [m/s]", "contact": "Foot contact (BCE)"}
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.8))
    for ax, key in zip(axes, keys):
        title = titles[key]
        ax.plot(ep, [h[f"train_{key}"] for h in history], color=C1, label="train")
        ax.plot(ep, [h[f"val_{key}"] for h in history], color=C2, label="val")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if key == "total":
            best = int(np.argmin([h["val_total"] for h in history]))
            ax.axvline(ep[best], color=TEXT2, lw=1, ls="--")
            ax.annotate(f"best val {history[best]['val_total']:.4f} @ {ep[best]}",
                        xy=(ep[best], history[best]["val_total"]), xytext=(6, 12),
                        textcoords="offset points", color=TEXT2, fontsize=9)
            ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_angle_errors(summary, path):
    """Bar chart of angle / angular-velocity / acceleration MAE ± std per joint, by class."""
    groups = [("overall", summary["overall"])] + list(summary["by_class"].items())
    colors = [C1, C2, C3, "#f2a600"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
    x = np.arange(len(ANGLE_NAMES))
    width = 0.8 / len(groups)
    for ax, (key, unit) in zip(axes, [("angle_deg", "deg"), ("ang_vel_deg_s", "deg/s"),
                                      ("ang_acc_deg_s2", "deg/s²")]):
        for gi, (name, s) in enumerate(groups):
            m = [s[key][n]["mean"] for n in ANGLE_NAMES]
            sd = [s[key][n]["std"] for n in ANGLE_NAMES]
            ax.bar(x + (gi - (len(groups) - 1) / 2) * width, m, width * 0.92, yerr=sd,
                   color=colors[gi % len(colors)], label=name, error_kw=dict(ecolor=TEXT2, lw=1, capsize=2))
        ax.set_xticks(x, [n.replace("_", " ") for n in ANGLE_NAMES])
        ax.set_ylabel(f"MAE [{unit}]")
        ax.set_title({"angle_deg": "Joint angle", "ang_vel_deg_s": "Angular velocity",
                      "ang_acc_deg_s2": "Angular acceleration"}[key])
        ax.grid(axis="x", visible=False)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_angle_traces(angles_pred, angles_gt, title, path):
    """Predicted vs ground-truth sagittal angles of one clip (3 joints x 2 sides)."""
    t = np.arange(len(angles_gt)) / FPS
    fig, axes = plt.subplots(3, 2, figsize=(11, 7), sharex=True)
    for i, n in enumerate(ANGLE_NAMES):
        ax = axes[i // 2, i % 2]
        ax.plot(t, angles_gt[:, i], color=C1, label="ground truth")
        ax.plot(t, angles_pred[:, i], color=C2, label="predicted")
        ax.set_title(n.replace("_", " ") + " flexion")
        ax.set_ylabel("deg")
    for ax in axes[-1]:
        ax.set_xlabel("time [s]")
    axes[0, 0].legend(loc="upper right")
    fig.suptitle(title, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
