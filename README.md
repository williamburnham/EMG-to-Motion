# EMG-to-Motion

A small, modular PyTorch framework for regressing full-body gait motion (HumanML3D 263-dim
representation) from surface EMG, using the **ElMo3D** `gait_healthy_and_stroke` build.

Models: **CNN**, **LSTM**, **GRU**, **Transformer**. Each lives in its own file and has its
own settings file, so they can be tuned independently.

---

## 1. Installation

```bash
conda activate E2M                    # or any Python >= 3.10 environment
# GPU: install the CUDA build of PyTorch first (driver 535 / CUDA 12.2 supports cu121)
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## 2. Quick start

```bash
python train.py                         # train the model selected in config.json
python train.py --model lstm            # pick another model without editing config.json
python train.py --model transformer --model_config model_configs/transformer_big.json --name big
python train.py --resume runs/<run>     # continue an interrupted run from its last.pt

python train_all.py                     # train every model one after another, then compare
python train_all.py --models cnn gru --name baseline

python sample.py --run runs/<run>                       # generate + animate 3 random test clips
python sample.py --run runs/<run> --clips 10KS-Strk-GaitGr-0006-0101 --view global
python sample.py --run runs/<run> --emg my_recording.npy  # your own EMG (no ground truth)

python evaluate.py --run runs/<run>                         # best.pt on the test split
python evaluate.py --run runs/<run> --checkpoint epoch_0100 --split val --save_predictions
```

Training shows an epoch progress bar (train / val / best loss, learning rate) and a nested
per-batch bar; one summary line per epoch is also written to `runs/<run>/train.log`.
When training ends, the best checkpoint is evaluated on the test split automatically.

`train_all.py` runs `train.py` for each model in turn, with the same `config.json` and each
model's own settings file. Every run gets its normal run directory, tagged with a shared name
(`all_<date>_<time>` by default). If a model fails, the next one still starts. At the end a
table of the main test metrics (pose MPJPE, global MPJPE, angle MAE ± std, angular velocity
and acceleration MAE, contact F1) is printed and saved to `runs/comparison_<tag>.csv`.

## 3. Project layout

```
config.json              main settings (data, model choice, split, training)
model_configs/           one settings file per model (architecture + optimiser)
  cnn.json  lstm.json  gru.json  transformer.json
models/                  one file per model + registry (models/__init__.py)
  cnn.py  lstm.py  gru.py  transformer.py  _rnn.py (shared LSTM/GRU code)
utils/
  data_utils.py          loading, EMG/motion alignment, masks, splits, normalisation, datasets
  motion_utils.py        HumanML3D layout, joint recovery, joint angles (differentiable)
  losses.py              motion reconstruction loss
  metrics.py             evaluation metrics + aggregation
  evaluation.py          whole-clip sliding-window inference, result writing
  plot_utils.py          loss curves, error bar charts, angle traces
  checkpoint_utils.py    save / load / resolve checkpoints
  common.py              config loading, seeding, device
train.py  evaluate.py  train_all.py  sample.py
runs/                    one folder per training run (created automatically)
```

## 4. Configuration

### `config.json`

| Key | Default | Meaning |
|---|---|---|
| `data_dir` | `../../MoE3D_release/ElMo3D/dataset_build/gait_healthy_and_stroke` | ElMo3D build (relative paths are relative to this project folder) |
| `model` | `transformer` | `cnn`, `lstm`, `gru` or `transformer` |
| `model_config` | `null` | settings file; `null` means `model_configs/<model>.json` |
| `split.mode` | `subdataset` | `subdataset` or `participant` (see §5.4) |
| `split.test_subdatasets` | `["10KH", "10KS"]` | test set in `subdataset` mode |
| `split.val_fraction` | `0.15` | fraction of participants used for validation |
| `split.test_fraction` | `0.15` | fraction of participants used for test (`participant` mode only) |
| `use_mirrored` | `true` | include the left/right-mirrored `M…` clips |
| `window_frames` | `40` | training window length in motion frames (40 frames = 2 s) |
| `epochs` | `300` | maximum epochs |
| `batch_size` | `64` | windows per batch |
| `early_stopping_patience` | `40` | stop after this many epochs without a better validation loss |
| `checkpoint_every` | `25` | also save `epoch_XXXX.pt` every N epochs (`0` = off) |
| `loss.lambda_vel` | `1.0` | weight of the velocity term |
| `loss.lambda_foot` | `1.0` | weight of the foot-skate term |
| `loss.lambda_contact` | `1.0` | weight of the foot-contact classification (BCE) term |
| `mixed_precision` | `true` | fp16 autocast on CUDA (ignored on CPU) |
| `device` | `auto` | `auto`, `cuda`, `cuda:1`, `cpu` |
| `seed` | `42` | seeds Python/NumPy/PyTorch **and the data split** |
| `output_dir` | `runs` | where run folders are created |

### Model settings files (`model_configs/<model>.json`)

```json
{
  "model": { ...architecture keyword arguments of models/<model>.py... },
  "optim": { "lr": 0.0002, "weight_decay": 0.0001, "grad_clip": 1.0,
             "scheduler_factor": 0.5, "scheduler_patience": 10 }
}
```

| Model | `model` keys |
|---|---|
| `cnn` | `hidden`, `num_blocks`, `kernel_size` (odd), `dilation_growth`, `dilation_cycle`, `dropout` |
| `lstm` / `gru` | `hidden_size`, `num_layers`, `bidirectional`, `dropout` |
| `transformer` | `d_model`, `nhead`, `num_layers`, `dim_feedforward`, `dropout` |

The optimiser is AdamW, and the learning rate is halved (`scheduler_factor`) when the
validation loss stops improving for `scheduler_patience` epochs (ReduceLROnPlateau).

**Parameter search:** copy a settings file (e.g. `model_configs/lstm_h512.json`), change
values, and run `python train.py --model lstm --model_config model_configs/lstm_h512.json --name h512`.
Each run stores a copy of the exact settings it used, so runs stay comparable.

## 5. Data pipeline

### 5.1 The dataset

The build holds 4,052 paired clips (2,026 originals + their mirrors) from 7 sub-datasets:

| Sub-dataset | Class | Notes |
|---|---|---|
| 138H, G120, 24MP, 9WRT, 10KH | healthy | 24MP and 9WRT are treadmill trials translated to overground |
| 50ST, 10KS | stroke | |

* **EMG**: `emg/<name>.npy`, `[20, N]`, processed envelope (µV), 100 Hz. Channels:
  `RERS LERS RRF LRF RVL LVL RBF LBF RST LST RTA LTA RGAS LGAS RLG LLG RSOL LSOL RIL LIL`.
* **Motion**: `motion/new_joint_vecs/<name>.npy`, `[T, 263]`, 20 fps, all subjects retargeted
  to the same HumanML3D skeleton.

### 5.2 Alignment

The 263-dim vector loses one frame (`T = frames - 1`), while the EMG covers all frames:
`N = 5·(T+1)` holds for every file. The first `5·T` EMG samples are kept and reshaped to
`[T, 5, 20]`, so motion frame *t* is paired with the 5 EMG samples of that 50 ms interval.

### 5.3 Missing channels and joints (masks)

Sub-datasets record different muscles and markers. Missing data is stored as **exact zeros**,
which a model could otherwise read as "silent muscle" or "joint at the origin":

| Sub-dataset | Unrecorded EMG | Unmeasured joints |
|---|---|---|
| 10KH, 10KS | ERS, VL, ST, LG, SOL, IL | spine, neck, head, arms (only pelvis + legs) |
| 9WRT, G120 | one leg only (+ ERS, IL) | 9WRT: neck, head, arms |
| 24MP | ERS, BF | – |
| 138H, 50ST | LG, SOL, IL (+ some per-trial dropouts) | – |

* **EMG**: a channel that is all zeros in a clip is *unrecorded*. Unrecorded channels are set to 0
  after normalisation, and the 20-dim channel mask is appended to the model input. Model input
  per frame = 5×20 normalised samples + 20 mask values = **120 dims**.
* **Motion**: a joint whose positions are all zero in a clip is *unmeasured*. Its position,
  rotation and velocity dims are excluded from the loss, the normalisation statistics and
  all metrics.

### 5.4 Splits

All splits are **participant-disjoint**, and every clip stays in the same split as its mirror
(otherwise the mirror of a test clip would be in training).

* `subdataset` (default): `test_subdatasets` (10KH + 10KS = 20 participants, 226 clips) are
  held out completely. The remaining sub-datasets are split into train / val by participant
  (`val_fraction`, within each sub-dataset). This tests generalisation to an unseen lab/protocol.
* `participant`: within each sub-dataset, participants are split train / val / test
  (`1 - val - test`, `val_fraction`, `test_fraction`).

The split is saved to `runs/<run>/split.json`. The same `seed` and settings reproduce it exactly.

### 5.5 Normalisation (training split only)

Computed on the training split only and saved to `runs/<run>/norm_stats.npz`:
* EMG: per-channel mean / std, using only clips where that channel was recorded.
* Motion: per-dimension mean; std shared within each HumanML3D feature block (as in
  HumanML3D's own `Mean.npy`/`Std.npy`), using only measured joints.

The `Mean.npy`/`Std.npy`/`emg_*.npy` in the build are **not** used: they include test data
and the zero-filled channels.

### 5.6 Windows and whole-clip inference

Clips are 15–195 frames long. Training uses random 40-frame windows (each clip contributes
`ceil(T/40)` windows per epoch). Validation uses fixed, consecutive 40-frame tiles. Shorter
clips and tails are zero-padded, and a `valid` mask excludes the padding from the loss.

Evaluation predicts **whole clips** with overlapping 40-frame windows (hop 20), blended with
triangular weights. Every model therefore only sees sequences of the length it was trained on.
This matters for the Transformer's positional encoding.

## 6. Loss

$$
L_m = \lVert \hat m - m \rVert_1 + \lambda_{vel}\,\lVert \Delta\hat m - \Delta m \rVert_1 + \lambda_{foot}\,L_{foot} + \lambda_{contact}\,\mathrm{BCE}(\hat c, c)
$$

* $m$, $\hat m$: normalised 263-dim frames **without** the 4 foot-contact dims. $\Delta$:
  difference between consecutive frames. Both L1 terms are averaged over valid frames and
  measured dims (§5.3).
* **Foot contacts** (dims 259–262: L ankle, L ball of foot, R ankle, R ball of foot) are binary,
  so they are trained as a classification target. The model's outputs for these 4 dims are
  **logits** $\hat c$, trained with binary cross-entropy against the 0/1 labels $c$. At
  inference `output_to_motion()` (in `utils/motion_utils.py`) turns them into 0/1 labels
  (sigmoid > 0.5), so predictions are valid HumanML3D vectors.
  The labels follow HumanML3D's rule: contact = 1 when the joint moves less than 0.002 m²
  (squared distance) between frames, i.e. slower than ≈ 0.89 m/s.
* $L_{foot}$: mean L1 speed (m/s) of the four foot joints (L/R ankle, L/R ball of foot) in the
  **predicted** motion, at frames where the **ground-truth** contact label is 1. Joints are
  recovered from the de-normalised prediction (root trajectory integrated), so the term
  penalises foot sliding caused by the root motion as well as by the pose.
  Note: the ground truth itself scores ≈ 0.2 m/s on this term, because the contact threshold
  above is loose (a foot moving at up to ≈ 0.89 m/s counts as in contact). It acts as a
  regulariser, and its minimum is not 0 for real motion.

The loss plots show every term for train and val (`loss.png`).

## 7. Evaluation metrics

All metrics are computed on whole test clips, from the de-normalised predicted and ground-truth
263-dim motion, using **measured joints only**. Positions are in millimetres on the
**standardised HumanML3D skeleton** (every subject is retargeted to the same body), so mm
errors are comparable across subjects but are not in each subject's true body size.

| Metric | Definition |
|---|---|
| **MPJPE (pose)** `mpjpe_mm` | Mean Euclidean joint error after centring both skeletons on the pelvis, in the body's own facing frame (taken directly from the 263-dim joint positions). Measures **pose only**: independent of where the body is and which way it faces. Averaged over measured non-pelvis joints. **This is the main position metric.** |
| **MPJPE (global)** `global_mpjpe_mm` | Mean joint error after recovering global positions: root rotation and position are integrated from the predicted velocities, starting at the origin facing +Z (as in HumanML3D). Includes trajectory drift, so it grows with clip length. |
| **Root trajectory** `root_traj_mm` | Error of the integrated pelvis position alone (x, height, z). Reported separately because velocity integration drifts. |
| **Joint angle MAE** `angle_deg` | Sagittal flexion angles of hip, knee and ankle (L and R), from the joint positions (see below). |
| **Angular velocity MAE** `ang_vel_deg_s` | Error of the first difference of each angle × 20 fps (deg/s). |
| **Angular acceleration MAE** `ang_acc_deg_s2` | Error of the second difference × 20² (deg/s²). Sensitive to jitter. |
| **Foot contact** `contact` | Accuracy, precision, recall and F1 of the predicted 0/1 contact labels, per foot joint and overall, plus `gt_contact_rate` (see below). |

**Joint angles.** For every frame a body frame is built: *lateral* = L_hip − R_hip,
*up* = vertical (orthogonalised against lateral), *forward* = lateral × up. Segments are
projected onto the sagittal (up, forward) plane, and each segment angle is measured from
"straight down":

* hip flexion = thigh inclination (positive: knee in front of hip)
* knee flexion = thigh angle − shank angle (positive: flexed, negative: hyperextended)
* ankle dorsiflexion = foot angle − shank angle − 90° (positive: toes towards shin)

The vertical is used instead of a pelvis/trunk axis because 10KH/10KS have no spine joints,
so pelvic tilt is not available for every sub-dataset. Hip flexion is therefore relative
to vertical rather than to the pelvis. The SMPL "foot" joint is the ball of the foot, so absolute
ankle angles carry a constant skeleton offset, which cancels in
the errors.

**Mean ± std.** For each group, the absolute per-frame errors of all clips are pooled. The
mean (MAE) and standard deviation of that pool are reported. Groups: **overall**,
**by class** (healthy / stroke) and **by sub-dataset**. Mirrored clips are included when
`use_mirrored` is true.

**Foot contact scores** are computed from the confusion counts pooled over all frames of a
group, so they have no ± std. `gt_contact_rate` is the fraction of frames labelled contact,
which equals the accuracy of always predicting "contact". Contact frames dominate slow gait
(≈ 80 % of the 10KH/10KS test frames), so **compare accuracy against `gt_contact_rate`**, or
use F1, rather than reading accuracy on its own.

## 8. Run outputs

```
runs/<model>_<date>_<time>[_name]/
  config.json  model_config.json     exact settings used
  split.json  norm_stats.npz         data split and training-set normalisation
  train.log  history.csv  loss.png   per-epoch losses (total, rec, vel, foot, contact), lr, time
  checkpoints/
    best.pt                          lowest validation loss of this run (weights only)
    last.pt                          latest epoch, full state (used by --resume)
    epoch_XXXX.pt                    every `checkpoint_every` epochs, full state
  eval_test_best/                    written at the end of training / by evaluate.py
    metrics.txt  metrics.json        overall / by class / by sub-dataset, mean ± std
    per_clip.csv                     mean errors + contact accuracy / F1 per clip
    angle_errors.png                 angle, velocity, acceleration MAE ± std per joint
    example_<clip>.png               predicted vs true angle traces (median-error clip per class)
    predictions.npz                  (with --save_predictions) predicted 263-dim motion per clip
                                     (de-normalised, contacts as 0/1)
```

## 9. Generating motion (`sample.py`)

`sample.py` runs a trained model on EMG and saves the generated motion, plus a video of it.
The models are deterministic, so the same EMG always gives the same motion.

**What to generate** (pick one; the default is 3 random clips from the test split):
* `--split test|val|train --n N --seed S`: random clips from a split of that run. Mirrored
  clips are skipped unless you pass `--include_mirrored`.
* `--clips NAME [NAME ...]`: specific dataset clips. Clips from the run's training split are
  marked `train` in the summary, because their errors are optimistic.
* `--emg FILE [FILE ...]`: your own EMG, with no ground truth. It must be preprocessed like the
  dataset: processed envelope in µV, `[20, N]` channels-first at 100 Hz, in the ElMo3D channel
  order (§5.1), with all-zero rows for unrecorded channels. `.npz` files need `emg` (and `fs`).

**Output**, in `runs/<run>/samples_<checkpoint>/` (or `--out`):

```
new_joint_vecs/<name>.npy   predicted 263-dim motion (de-normalised, contacts 0/1)
new_joints/<name>.npy       predicted global joint positions [T, 22, 3], metres
<name>.mp4                  skeleton (predicted orange over ground-truth blue) + 6 angle traces
<name>_angles.png           predicted vs true hip / knee / ankle angles (dataset clips only)
```

The ground-truth skeleton is drawn only up to its first unmeasured joint. For 10KH/10KS that
means legs and pelvis only. `--view local` (default) shows the pose in place; `--view global` follows
the integrated trajectory, so drift is visible. `--format gif` writes GIFs instead of MP4 (MP4
needs ffmpeg). `--no_video` skips rendering, which takes about 0.3 s per frame (≈ 1 min
for a 195-frame clip).

The `new_joints` files use the dataset's own layout, so ElMo3D's viewer can play them, and it
pairs the EMG by clip name:
`python visualise_tool.py runs/<run>/samples_best/new_joints/<name>.npy`.

## 10. Adding a model

1. Create `models/<name>.py` with `build(in_dim, out_dim, **settings) -> nn.Module`, whose
   `forward(x, valid)` maps `x [B, T, 120]` and `valid [B, T]` (bool, padding at the end) to `[B, T, 263]`
   (normalised motion, with logits in the 4 contact dims; a plain linear output head does this).
2. Register it in `MODELS` in `models/__init__.py`.
3. Add `model_configs/<name>.json` with `model` and `optim` sections.
