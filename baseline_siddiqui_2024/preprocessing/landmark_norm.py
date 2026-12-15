"""Signer-invariant feature transform for raw MediaPipe [T,258] landmark sequences.

Raw contract (unchanged, shared with the root app):
    [0:63]    hand slot 0, 21 x (x, y, z)   -- detector order, NOT left/right
    [63:126]  hand slot 1, 21 x (x, y, z)
    [126:258] pose, 33 x (x, y, z, visibility)

Problems with feeding raw values to a classifier:
  * coordinates are absolute image positions, so they encode where the signer sat
    and how far from the camera they were, not what they signed;
  * the two hand slots are in detector order, so the same physical hand jumps
    between slots from frame to frame and clip to clip;
  * detector dropouts produce zero frames in the middle of a movement.

This module fixes those issues deterministically, so the same function can run
offline (training/evaluation) and online (webcam window):
  1. hands are re-assigned to the person's left/right by distance to the pose wrists;
  2. short detector gaps are linearly interpolated;
  3. everything is expressed relative to the shoulder centre and scaled by
     shoulder width (body frame), and hand shape is expressed relative to the
     wrist and scaled by palm size (shape frame);
  4. frame-to-frame velocities are appended.
"""
from __future__ import annotations

import numpy as np

RAW_FEATURES = 258
N_POSE_KEEP = 25  # upper body: face, shoulders, arms, hands, hips (legs are rarely visible)
L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST = 11, 12, 15, 16
# Pose landmark pairs swapped by a horizontal mirror.
POSE_MIRROR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
                     (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
MAX_GAP = 8  # frames (of 48) that may be bridged by interpolation
OUT_FEATURES = N_POSE_KEEP * 2 + 2 * 21 * 2 + 2 * 21 * 3 + 2 + (N_POSE_KEEP * 2 + 2 * 21 * 2)


def split_raw(raw: np.ndarray):
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] < RAW_FEATURES:
        raise ValueError(f"expected [T,{RAW_FEATURES}] landmarks, got {raw.shape}")
    hands = raw[:, :126].reshape(-1, 2, 21, 3).copy()
    pose = raw[:, 126:RAW_FEATURES].reshape(-1, 33, 4).copy()
    return hands, pose


def join_raw(hands: np.ndarray, pose: np.ndarray) -> np.ndarray:
    return np.concatenate([hands.reshape(len(hands), -1), pose.reshape(len(pose), -1)], axis=1)


def _present(hands: np.ndarray) -> np.ndarray:
    return np.abs(hands).sum(axis=(2, 3)) > 0  # [T,2]


def _interp_gaps(values: np.ndarray, present: np.ndarray, max_gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Linearly fill interior gaps of length <= max_gap; values [T,...], present [T]."""
    values = values.copy()
    present = present.copy()
    idx = np.flatnonzero(present)
    for a, b in zip(idx[:-1], idx[1:]):
        gap = b - a - 1
        if 0 < gap <= max_gap:
            for k in range(1, gap + 1):
                w = k / (gap + 1)
                values[a + k] = (1 - w) * values[a] + w * values[b]
            present[a + 1:b] = True
    return values, present


def canonical_hands(hands: np.ndarray, pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Re-order hand slots to (person-left, person-right) using pose wrists."""
    present = _present(hands)  # [T,2]
    pose_ok = np.abs(pose[:, [L_WRIST, R_WRIST], :2]).sum(axis=(1, 2)) > 0
    wrists = hands[:, :, 0, :2]  # [T,slot,2]
    pw = pose[:, [L_WRIST, R_WRIST], :2]  # [T,side,2]
    d = np.linalg.norm(wrists[:, :, None, :] - pw[:, None, :, :], axis=-1)  # [T,slot,side]
    # swap == True means slot0 -> side1 and slot1 -> side0
    both = present[:, 0] & present[:, 1]
    swap_both = d[:, 0, 0] + d[:, 1, 1] > d[:, 0, 1] + d[:, 1, 0]
    only0 = present[:, 0] & ~present[:, 1]
    only1 = present[:, 1] & ~present[:, 0]
    swap_only0 = d[:, 0, 1] < d[:, 0, 0]  # slot0 is closer to side1
    swap_only1 = d[:, 1, 0] < d[:, 1, 1]  # slot1 is closer to side0
    swap = np.where(both, swap_both, np.where(only0, swap_only0, np.where(only1, swap_only1, False)))
    # No body: person-left appears on the image right (larger x) in an unmirrored camera.
    nb_both = both & (wrists[:, 0, 0] < wrists[:, 1, 0])
    nb_single = (only0 & (wrists[:, 0, 0] < 0.5)) | (only1 & (wrists[:, 1, 0] >= 0.5))
    swap = np.where(pose_ok, swap, nb_both | nb_single)
    out = np.where(swap[:, None, None, None], hands[:, ::-1], hands)
    return out, _present(out)


def transform(raw: np.ndarray) -> np.ndarray:
    """[T,258] raw MediaPipe landmarks -> [T,OUT_FEATURES] normalized features."""
    hands, pose = split_raw(raw)
    T = len(hands)
    hands, present = canonical_hands(hands, pose)
    for side in range(2):
        hands[:, side], present[:, side] = _interp_gaps(hands[:, side], present[:, side], MAX_GAP)
    pose_present = np.abs(pose[:, :, :3]).sum(axis=(1, 2)) > 0
    pose_xy, pose_present = _interp_gaps(pose[:, :, :2], pose_present, T)
    if pose_present.any():
        ok = pose_present
        sh = pose_xy[ok][:, [L_SHOULDER, R_SHOULDER]]
        center = np.median(sh.mean(axis=1), axis=0)
        scale = float(np.median(np.linalg.norm(sh[:, 0] - sh[:, 1], axis=-1)))
        # forward/backward fill frames with no pose at all
        first = np.flatnonzero(ok)
        pose_xy[: first[0]] = pose_xy[first[0]]
        pose_xy[first[-1] + 1:] = pose_xy[first[-1]]
    else:
        center = np.array([0.5, 0.5], dtype=np.float32)
        scale = 0.25
    scale = max(scale, 1e-3)

    body_pose = (pose_xy[:, :N_POSE_KEEP] - center) / scale  # [T,25,2]
    body_hands = (hands[..., :2] - center) / scale  # [T,2,21,2]
    wrist = hands[:, :, :1, :]
    palm = np.linalg.norm(hands[:, :, 9, :2] - hands[:, :, 0, :2], axis=-1)[..., None, None]
    shape = (hands - wrist) / np.maximum(palm, 1e-3)  # [T,2,21,3]
    mask = present[:, :, None, None].astype(np.float32)
    body_hands *= mask
    shape *= mask

    pos = np.concatenate([body_pose.reshape(T, -1), body_hands.reshape(T, -1)], axis=1)
    vel = np.zeros_like(pos)
    vel[1:] = pos[1:] - pos[:-1]
    # velocities of a hand are only meaningful when it is present in both frames
    if T > 1:
        both = (present[1:] & present[:-1]).astype(np.float32)  # [T-1,2]
        hand_mask = np.repeat(both, 42, axis=1)
        vel[1:, N_POSE_KEEP * 2:] *= hand_mask
    feats = np.concatenate([pos, shape.reshape(T, -1), present.astype(np.float32), vel * 4.0], axis=1)
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(feats, -10, 10).astype(np.float32)


# ---------------------------------------------------------------------------
# Training-time augmentation in raw landmark space (applied before transform).
# ---------------------------------------------------------------------------

def resample_time(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) == n:
        return x
    if len(x) == 1:
        return np.repeat(x, n, axis=0).astype(np.float32)
    pos = np.linspace(0.0, len(x) - 1, n)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(x) - 1)
    w = (pos - lo).reshape((n,) + (1,) * (x.ndim - 1))
    return ((1 - w) * x[lo] + w * x[hi]).astype(np.float32)


def augment(raw: np.ndarray, rng: np.random.Generator, mirror_p: float = 0.0) -> np.ndarray:
    hands, pose = split_raw(raw)
    T = len(hands)
    hp, pp = _present(hands), np.abs(pose[:, :, :3]).sum(axis=(1, 2)) > 0
    # temporal crop + speed change
    if rng.random() < 0.8:
        keep = rng.uniform(0.8, 1.0)
        length = max(4, int(round(T * keep)))
        start = rng.integers(0, T - length + 1)
        hands, pose = hands[start:start + length], pose[start:start + length]
        hp, pp = hp[start:start + length], pp[start:start + length]
        hands = resample_time(hands, T)
        pose = resample_time(pose, T)
        hp = resample_time(hp.astype(np.float32), T) > 0.99
        pp = resample_time(pp.astype(np.float32), T) > 0.99
    # spatial affine around image centre
    theta = np.deg2rad(rng.uniform(-12, 12))
    sx, sy = rng.uniform(0.85, 1.15), rng.uniform(0.85, 1.15)
    shear = rng.uniform(-0.1, 0.1)
    A = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]) @ \
        np.array([[sx, shear], [0, sy]])
    c = np.array([0.5, 0.5])
    hands[..., :2] = (hands[..., :2] - c) @ A.T + c
    pose[..., :2] = (pose[..., :2] - c) @ A.T + c
    hands[..., :2] += rng.normal(0, 0.003, hands[..., :2].shape)
    pose[..., :2] += rng.normal(0, 0.003, pose[..., :2].shape)
    if rng.random() < mirror_p:
        hands[..., 0] = 1.0 - hands[..., 0]
        pose[..., 0] = 1.0 - pose[..., 0]
        perm = np.arange(33)
        for a, b in POSE_MIRROR_PAIRS:
            perm[a], perm[b] = b, a
        pose = pose[:, perm]
    # simulated detector dropout
    drop = rng.random((T, 2)) < rng.uniform(0, 0.15)
    hp = hp & ~drop
    hands *= hp[:, :, None, None]
    pose *= pp[:, None, None]
    return join_raw(hands, pose)
