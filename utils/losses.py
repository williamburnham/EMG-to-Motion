"""Motion reconstruction loss.

    L_m = || m_hat - m ||_1  +  lambda_vel * || dm_hat - dm ||_1
          + lambda_foot * L_foot  +  lambda_contact * BCE(c_hat, c)

* m are normalised 263-dim frames WITHOUT the 4 foot-contact dims; d is the frame-to-frame
  difference. Both L1 terms average over valid (non-padded) frames and measured feature dims
  only (joints a sub-dataset did not capture are zero-filled and excluded).
* Foot contacts (dims 259:263) are a classification target: the model's outputs for those
  dims are LOGITS, trained with binary cross-entropy against the 0/1 ground-truth labels.
  Use utils.motion_utils.output_to_motion() to turn a model output into a 263-dim vector.
* L_foot (foot-skate term): predicted global velocity of the four foot joints
  (L/R ankle, L/R ball of foot) at frames where the GROUND-TRUTH foot contact label is 1,
  L1 norm in m/s. Joints are recovered from the de-normalised prediction, so the term
  is driven by the predicted root motion as well as the local pose.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .motion_utils import CONTACT, FOOT_JOINTS, FPS, MOTION_DIM, recover_joints


def _masked_mean(err, mask):
    mask = mask.to(err.dtype)
    return (err * mask).sum() / mask.sum().clamp_min(1.0)


class MotionLoss(nn.Module):
    def __init__(self, motion_mean, motion_std, lambda_vel=1.0, lambda_foot=1.0, lambda_contact=1.0):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(motion_mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(motion_std, dtype=torch.float32))
        regress = torch.ones(MOTION_DIM, dtype=torch.bool)
        regress[CONTACT] = False
        self.register_buffer("regress", regress)
        self.lambda_vel = lambda_vel
        self.lambda_foot = lambda_foot
        self.lambda_contact = lambda_contact

    def forward(self, pred, target, valid, fmask):
        """pred/target [B,T,263] (pred contact dims = logits), valid [B,T] bool, fmask [B,263] bool."""
        pred, target = pred.float(), target.float()
        m = valid[:, :, None] & (fmask & self.regress)[:, None, :]      # [B,T,263]
        rec = _masked_mean((pred - target).abs(), m)

        dp, dt = pred[:, 1:] - pred[:, :-1], target[:, 1:] - target[:, :-1]
        mv = m[:, 1:] & m[:, :-1]
        vel = _masked_mean((dp - dt).abs(), mv)

        t = target * self.std + self.mean
        gt_contact = (t[..., CONTACT] > 0.5).float()                     # [B,T,4]
        bce = F.binary_cross_entropy_with_logits(pred[..., CONTACT], gt_contact, reduction="none")
        contact = _masked_mean(bce, valid[..., None].expand_as(bce))

        foot = pred.new_zeros(())
        if self.lambda_foot > 0:
            p = pred * self.std + self.mean
            feet = recover_joints(p)[:, :, FOOT_JOINTS]                 # [B,T,4,3]
            fv = (feet[:, 1:] - feet[:, :-1]).abs().sum(-1) * FPS       # [B,T-1,4] m/s
            on = (gt_contact[:, :-1] > 0.5) & (valid[:, 1:] & valid[:, :-1])[..., None]
            foot = _masked_mean(fv, on)

        total = rec + self.lambda_vel * vel + self.lambda_foot * foot + self.lambda_contact * contact
        return total, {"rec": rec.detach(), "vel": vel.detach(), "foot": foot.detach(),
                       "contact": contact.detach()}
