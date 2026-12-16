"""HumanML3D 263-dim motion representation helpers (differentiable, PyTorch).

Layout of one 263-dim frame (22-joint SMPL skeleton, 20 fps):
    [0]        root angular velocity about Y (rad / frame)
    [1:3]      root linear velocity in X/Z, expressed in the root's facing frame (m / frame)
    [3]        root height Y (m)
    [4:67]     21 joint positions relative to the root, in the root's facing frame (m)
    [67:193]   21 joint rotations, 6D continuous representation
    [193:259]  22 joint velocities, in the root's facing frame (m / frame)
    [259:263]  foot contacts (0/1): left ankle, left foot, right ankle, right foot

Joint indices (SMPL / HumanML3D):
    0 pelvis, 1 L_hip, 2 R_hip, 3 spine1, 4 L_knee, 5 R_knee, 6 spine2,
    7 L_ankle, 8 R_ankle, 9 spine3, 10 L_foot, 11 R_foot, 12 neck,
    13 L_collar, 14 R_collar, 15 head, 16 L_shoulder, 17 R_shoulder,
    18 L_elbow, 19 R_elbow, 20 L_wrist, 21 R_wrist
"""
import math

import torch
import torch.nn.functional as F

FPS = 20
EMG_HZ = 100
EMG_PER_FRAME = EMG_HZ // FPS  # 5 EMG samples per motion frame
N_JOINTS = 22
MOTION_DIM = 263

# Feature blocks of the 263-dim vector
ROOT_ROT_VEL = slice(0, 1)
ROOT_LIN_VEL = slice(1, 3)
ROOT_Y = slice(3, 4)
RIC = slice(4, 4 + (N_JOINTS - 1) * 3)                         # 4:67
ROT = slice(RIC.stop, RIC.stop + (N_JOINTS - 1) * 6)           # 67:193
VEL = slice(ROT.stop, ROT.stop + N_JOINTS * 3)                 # 193:259
CONTACT = slice(VEL.stop, VEL.stop + 4)                        # 259:263
FEATURE_BLOCKS = [ROOT_ROT_VEL, ROOT_LIN_VEL, ROOT_Y, RIC, ROT, VEL, CONTACT]

# Joints whose foot-contact labels are stored in CONTACT (same order)
FOOT_JOINTS = [7, 10, 8, 11]

# Joints used for the sagittal joint angles
J = dict(pelvis=0, hip_L=1, hip_R=2, knee_L=4, knee_R=5, spine3=9,
         ankle_L=7, ankle_R=8, foot_L=10, foot_R=11)
ANGLE_NAMES = ["hip_L", "hip_R", "knee_L", "knee_R", "ankle_L", "ankle_R"]


# --------------------------------------------------------------------------- quaternions
def qinv(q):
    return q * q.new_tensor([1.0, -1.0, -1.0, -1.0])


def qrot(q, v):
    """Rotate vectors v [...,3] by unit quaternions q [...,4] (w, x, y, z)."""
    qvec = q[..., 1:]
    uv = torch.cross(qvec, v, dim=-1)
    uuv = torch.cross(qvec, uv, dim=-1)
    return v + 2.0 * (q[..., :1] * uv + uuv)


# --------------------------------------------------------------------------- recovery
def recover_root(data):
    """Integrate root rotation / position from a [..., T, 263] tensor (de-normalised).

    Returns (root_quat [...,T,4], root_pos [...,T,3]); the trajectory starts at the
    origin facing +Z, exactly as in HumanML3D's recover_root_rot_pos.
    """
    rot_vel = data[..., 0]
    ang = torch.cumsum(F.pad(rot_vel[..., :-1], (1, 0)), dim=-1)
    zeros = torch.zeros_like(ang)
    quat = torch.stack([torch.cos(ang), zeros, torch.sin(ang), zeros], dim=-1)

    vxz = data[..., :-1, 1:3]
    vel = torch.stack([vxz[..., 0], torch.zeros_like(vxz[..., 0]), vxz[..., 1]], dim=-1)
    vel = F.pad(vel, (0, 0, 1, 0))                      # zero velocity for frame 0
    vel = qrot(qinv(quat), vel)
    pos = torch.cumsum(vel, dim=-2)
    pos = torch.stack([pos[..., 0], data[..., 3], pos[..., 2]], dim=-1)
    return quat, pos


def recover_joints(data):
    """Global joint positions [..., T, 22, 3] (metres) from de-normalised 263-dim data."""
    quat, root = recover_root(data)
    ric = data[..., RIC].reshape(*data.shape[:-1], N_JOINTS - 1, 3)
    q = qinv(quat)[..., None, :].expand(*ric.shape[:-1], 4)
    pos = qrot(q, ric)
    offset = torch.stack([root[..., 0], torch.zeros_like(root[..., 0]), root[..., 2]], dim=-1)
    pos = pos + offset[..., None, :]
    return torch.cat([root[..., None, :], pos], dim=-2)


def local_joints(data):
    """Pelvis-centred joint positions [..., T, 22, 3] in the body's facing frame.

    Independent of the global trajectory and heading: this is the 'pose' only.
    """
    ric = data[..., RIC].reshape(*data.shape[:-1], N_JOINTS - 1, 3)
    root_y = data[..., 3]
    shift = torch.stack([torch.zeros_like(root_y), root_y, torch.zeros_like(root_y)], dim=-1)
    ric = ric - shift[..., None, :]
    return torch.cat([torch.zeros_like(ric[..., :1, :]), ric], dim=-2)


# --------------------------------------------------------------------------- joint angles
def _unit(v, eps=1e-8):
    return v / (v.norm(dim=-1, keepdim=True) + eps)


def _segment_angle(seg, up, fwd):
    """Sagittal angle of a segment, measured from 'straight down' (positive = distal end forward)."""
    return torch.atan2((seg * fwd).sum(-1), -(seg * up).sum(-1))


def joint_angles(joints):
    """Sagittal-plane flexion angles in degrees, [..., T, 6] in ANGLE_NAMES order.

    A body frame is built per frame from the joint positions:
        lateral = L_hip - R_hip
        up      = vertical (+Y), orthogonalised against lateral
        forward = lateral x up
    The vertical is used instead of a trunk/pelvis axis because 10KH/10KS have no
    spine joints, so pelvic tilt is not available for every sub-dataset.
    Segments are projected onto the sagittal (up, forward) plane:
        hip flexion   = thigh inclination from vertical (positive = knee in front of hip)
        knee flexion  = thigh angle - shank angle (positive = flexed, negative = hyperextended)
        ankle dorsiflexion = foot angle - shank angle - 90 (positive = toes towards shin)
    The 'foot' joint of the SMPL skeleton is the ball of the foot, so ankle angles carry
    a constant skeleton offset; this cancels when computing errors.
    """
    lat = _unit(joints[..., J["hip_L"], :] - joints[..., J["hip_R"], :])
    up = torch.zeros_like(lat)
    up[..., 1] = 1.0
    up = _unit(up - (up * lat).sum(-1, keepdim=True) * lat)
    fwd = torch.cross(lat, up, dim=-1)

    out = {}
    for s in ("L", "R"):
        hip, knee = joints[..., J[f"hip_{s}"], :], joints[..., J[f"knee_{s}"], :]
        ankle, foot = joints[..., J[f"ankle_{s}"], :], joints[..., J[f"foot_{s}"], :]
        thigh = _segment_angle(knee - hip, up, fwd)
        shank = _segment_angle(ankle - knee, up, fwd)
        foota = _segment_angle(foot - ankle, up, fwd)
        out[f"hip_{s}"] = thigh
        out[f"knee_{s}"] = thigh - shank
        out[f"ankle_{s}"] = foota - shank - math.pi / 2
    ang = torch.stack([out[n] for n in ANGLE_NAMES], dim=-1)
    # wrap to (-pi, pi] so differences never jump by 2*pi
    ang = torch.atan2(torch.sin(ang), torch.cos(ang))
    return torch.rad2deg(ang)


# --------------------------------------------------------------------------- model output
def output_to_motion(out, mean, std, threshold=0.5):
    """Model output [..., 263] -> de-normalised HumanML3D vector [..., 263].

    All dims are de-normalised except the 4 foot-contact dims, which the models output as
    logits: they become binary 0/1 labels (sigmoid(logit) > threshold), as in HumanML3D.
    """
    mean = torch.as_tensor(mean, dtype=out.dtype, device=out.device)
    std = torch.as_tensor(std, dtype=out.dtype, device=out.device)
    motion = out * std + mean
    contact = (torch.sigmoid(out[..., CONTACT]) > threshold).to(out.dtype)
    return torch.cat([motion[..., :CONTACT.start], contact, motion[..., CONTACT.stop:]], dim=-1)


# --------------------------------------------------------------------------- masks
def joint_mask_from_motion(data):
    """Bool [22]: joints actually measured in this clip.

    Sub-datasets without upper-body / spine markers store those joints as exact zeros
    (positions, rotations and velocities). The root (pelvis) is always measured.
    """
    ric = data[..., RIC].reshape(*data.shape[:-1], N_JOINTS - 1, 3)
    measured = (ric.abs() > 0).flatten(0, -3).any(0).any(-1)   # [21]
    return torch.cat([measured.new_ones(1), measured])


def feature_mask_from_joint_mask(joint_mask):
    """Bool [263]: feature dims that carry real data for a given joint mask [22]."""
    m = torch.ones(MOTION_DIM, dtype=torch.bool)
    jm = joint_mask[1:]
    m[RIC] = jm.repeat_interleave(3)
    m[ROT] = jm.repeat_interleave(6)
    m[VEL] = joint_mask.repeat_interleave(3)
    return m
