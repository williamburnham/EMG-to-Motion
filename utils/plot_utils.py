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


# --------------------------------------------------------------------------- skeleton animation
# HumanML3D kinematic chains: right leg, left leg, spine/head, right arm, left arm
CHAINS = [[0, 2, 5, 8, 11], [0, 1, 4, 7, 10], [0, 3, 6, 9, 12, 15],
          [9, 14, 17, 19, 21], [9, 13, 16, 18, 20]]


def _to_axes(P):
    """World (x, y, z), Y-up -> mplot3d (x, -z, y). Swapping y/z alone would mirror the body."""
    P = np.asarray(P)
    return np.stack([P[..., 0], -P[..., 2], P[..., 1]], -1)


def _chains_for(joint_mask):
    """Cut every chain at its first unmeasured joint (zero-filled joints are not drawn)."""
    out = []
    for ch in CHAINS:
        keep = []
        for j in ch:
            if not joint_mask[j]:
                break
            keep.append(j)
        out.append(keep if len(keep) > 1 else [])
    return out


def animate_sample(path, pred_joints, title, gt_joints=None, gt_joint_mask=None,
                   angles_pred=None, angles_gt=None, view="local", fps=FPS, dpi=100,
                   progress=None):
    """Render predicted (and optionally ground-truth) skeletons + angle traces to mp4/gif.

    pred_joints / gt_joints: [T, 22, 3] metres, Y up. view='local' expects pose-only joints
    (pelvis fixed above the origin); view='global' follows the ground-truth (or predicted)
    root along its trajectory. The file type follows the extension of `path`.
    """
    from matplotlib import animation

    T = len(pred_joints)
    has_gt = gt_joints is not None
    has_angles = angles_pred is not None
    fig = plt.figure(figsize=(14 if has_angles else 7, 6.5))
    ax3 = fig.add_subplot(1, 2, 1, projection="3d") if has_angles else fig.add_subplot(projection="3d")
    ax3.set_title(title, color=TEXT, fontsize=10)
    ax3.view_init(elev=12, azim=-60)
    ax3.set_xticklabels([]), ax3.set_yticklabels([]), ax3.set_zticklabels([])

    skeletons = []          # (joints in axes coords, chains, colour, label)
    if has_gt:
        gm = gt_joint_mask if gt_joint_mask is not None else np.ones(22, bool)
        skeletons.append((_to_axes(gt_joints), _chains_for(gm), C1, "ground truth"))
    skeletons.append((_to_axes(pred_joints), _chains_for(np.ones(22, bool)), C2, "predicted"))
    lines = []
    for P, chains, col, lab in skeletons:
        ls = []
        for k, ch in enumerate(chains):
            (ln,) = ax3.plot([], [], [], color=col, lw=2.5, solid_capstyle="round",
                             label=lab if k == 0 else None)
            ls.append((ln, ch))
        lines.append((P, ls))
    ax3.legend(loc="upper left", bbox_to_anchor=(0.12, 0.92), frameon=False)

    centre = skeletons[0][0][:, 0]           # root of GT if present, else prediction
    half = 1.0

    def set_limits(i):
        if view == "global":
            cx, cy = centre[i, 0], centre[i, 1]
        else:
            cx, cy = 0.0, 0.0
        ax3.set_xlim(cx - half, cx + half)
        ax3.set_ylim(cy - half, cy + half)
        ax3.set_zlim(0, 2 * half)
        ax3.set_box_aspect((1, 1, 1))

    cursors = []
    if has_angles:
        t = np.arange(T) / fps
        gs = fig.add_gridspec(3, 2, left=0.55, right=0.98, top=0.92, bottom=0.08, hspace=0.45, wspace=0.3)
        for i, n in enumerate(ANGLE_NAMES):
            ax = fig.add_subplot(gs[i // 2, i % 2])
            if angles_gt is not None:
                ax.plot(t, angles_gt[:, i], color=C1, lw=1.5)
            ax.plot(t, angles_pred[:, i], color=C2, lw=1.5)
            ax.set_title(n.replace("_", " ") + " [deg]", fontsize=9)
            ax.tick_params(labelsize=8)
            cursors.append(ax.axvline(0, color=TEXT2, lw=1))
        ax3.set_position([-0.04, 0.0, 0.6, 0.95])

    def draw(i):
        for P, ls in lines:
            for ln, ch in ls:
                if ch:
                    ln.set_data_3d(P[i, ch, 0], P[i, ch, 1], P[i, ch, 2])
        set_limits(i)
        for c in cursors:
            c.set_xdata([i / fps, i / fps])
        return []

    anim = animation.FuncAnimation(fig, draw, frames=T, interval=1000 / fps, blit=False)
    if path.endswith(".gif"):
        writer = animation.PillowWriter(fps=fps)
    else:
        writer = animation.FFMpegWriter(fps=fps, bitrate=2400)
    cb = (lambda i, n: progress(i, n)) if progress else None
    anim.save(path, writer=writer, dpi=dpi, progress_callback=cb)
    plt.close(fig)
