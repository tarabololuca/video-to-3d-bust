"""
Generate a 3D-printable bust (chest up) as STL from a video of a person turning 360 degrees.

Usage (environment described in README.md / requirements.txt):
    python generate_bust.py                       # uses config.json next to this script
    python generate_bust.py --config other.json

Only "path" is required in the config; every other option has a default (see DEFAULTS
below and the README for a description of each option).

Common pipeline:
  1. person segmentation in every frame (MediaPipe Selfie Segmentation)
  2. per-frame rotation angle from optical flow on the head (real turns are not uniform)
  3. frame normalisation: head at the same size and height in every frame
  4. N frames evenly spaced in angle; frontal view detected from the face (MediaPipe Face Mesh)

Method "ai" (default):
  5. 4 views (front, sides, back), background removed, cropped at the chest -> Hunyuan3D-2mv
  6. alignment of the generated mesh to the real silhouettes (scale, position, mirroring)
  7. flat base, watertight simplification, scaling to mm, STL export
  Note: Hunyuan3D-2 is released under the Tencent Hunyuan 3D 2.0 Community License
  (non-commercial use; not licensed in the EU, the UK and South Korea).

Method "geometric":
  5. visual hull (voxel carving) with per-view refinement and bust trimming
  6. face detail from MediaPipe Face Mesh, depth calibrated on several views
  7. marching cubes, smoothing, STL export

Output in <output_dir>/<video name>/: <name>.stl, front_comparison.png, panorama.png
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")

import cv2
import numpy as np
import trimesh
from scipy import ndimage
from skimage.measure import marching_cubes

import mediapipe as mp

DEFAULTS = {
    # input / output
    "path": None,                       # video file, relative to the config file (required)
    "output_dir": "results",
    "height": None,                     # STL height in mm; null = real scale estimated from the face
    "method": "ai",                     # "ai" (Hunyuan3D-2mv) or "geometric" (visual hull)
    "save_frames": True,                # save the normalised frames in <output>/<name>/frames
    # frame analysis
    "num_frames": 60,                   # frames extracted from the video
    "chest_factor": 1.1,                # bottom cut: neck + factor * head height (~ chest line)
    "segmentation_threshold": 0.5,      # person mask threshold (0-1)
    "ipd_mm": 63.0,                     # mean interpupillary distance, used when height is null
    # AI method
    "ai_steps": 30,                     # diffusion steps (more = more faithful, slower)
    "ai_resolution": 384,               # resolution of the generated surface
    "ai_seed": 1234,                    # change it to get a different variant
    "ai_guidance_scale": 5.0,           # how strongly the model follows the input views
    "ai_model": "tencent/Hunyuan3D-2mv",
    "ai_model_subfolder": "hunyuan3d-dit-v2-mv",
    "ai_python": "%USERPROFILE%\\.venvs\\bodyface\\Scripts\\python.exe",  # env with torch
    "base_cut_fraction": 0.015,         # flat base cut, as a fraction of the model height
    "max_triangles": 400000,            # STL simplification (watertight-preserving)
    # geometric method
    "voxel_px": 2.0,                    # voxel size in video pixels (smaller = more detail)
    "tolerance": 0.05,                  # fraction of views allowed to reject a voxel
    "refinement_iterations": 3,         # view alignment iterations
    "mask_dilation_px": 3,              # silhouette dilation, tolerates small misalignments
    # images
    "panorama_views": 8,
    "panorama_height": 700,
}

WORK_WIDTH = 232       # frame width used for the rotation estimate


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------
def load_config(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if not cfg.get("path"):
        raise ValueError(f"{config_path}: missing 'path' (the video file)")
    unknown = sorted(set(cfg) - set(DEFAULTS))
    if unknown:
        log(f"Warning: unknown config options ignored: {', '.join(unknown)}")
    out = dict(DEFAULTS)
    out.update(cfg)
    if out["method"] not in ("ai", "geometric"):
        raise ValueError(f"'method' must be \"ai\" or \"geometric\", not {out['method']!r}")
    video = Path(str(cfg["path"]).replace("\\", os.sep))
    if not video.is_absolute():
        video = (config_path.parent / video).resolve()
    if not video.exists():
        raise FileNotFoundError(f"Video not found: {video}")
    out["video"] = video
    out["config_dir"] = config_path.parent.resolve()
    return out


# --------------------------------------------------------------------------------------
# Segmentation and mask utilities
# --------------------------------------------------------------------------------------
class Segmenter:
    def __init__(self, threshold: float = 0.5) -> None:
        self._seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0)
        self.threshold = threshold

    def mask(self, bgr: np.ndarray) -> np.ndarray:
        prob = self._seg.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).segmentation_mask
        m = (prob > self.threshold).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        # keep only the largest connected component (the person)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n > 2:
            big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            m = (lab == big).astype(np.uint8)
        return m.astype(bool)

    def close(self) -> None:
        self._seg.close()


def row_widths(mask: np.ndarray) -> np.ndarray:
    """Horizontal extent (right - left) of the mask for every row."""
    h, w = mask.shape
    any_row = mask.any(axis=1)
    left = np.argmax(mask, axis=1)
    right = w - 1 - np.argmax(mask[:, ::-1], axis=1)
    return np.where(any_row, right - left + 1, 0).astype(float)


def head_top(mask: np.ndarray) -> int:
    rows = np.nonzero(mask.sum(axis=1) >= 3)[0]
    return int(rows[0]) if len(rows) else 0


def find_neck(mask: np.ndarray) -> tuple[int, int]:
    """Return (top-of-head row, neck row) from a frontal silhouette."""
    h = mask.shape[0]
    widths = ndimage.uniform_filter1d(row_widths(mask), size=max(3, h // 60))
    top = head_top(mask)
    a, b = top, min(h - 1, top + int(0.25 * h))
    head_max = a + int(np.argmax(widths[a:b + 1]))
    c, d = head_max, min(h - 1, head_max + int(0.3 * h))
    neck = c + int(np.argmin(widths[c:d + 1]))
    return top, neck


# --------------------------------------------------------------------------------------
# Rotation and camera motion estimate
# --------------------------------------------------------------------------------------
@dataclass
class Trajectory:
    theta: np.ndarray        # angle (rad) of every frame, normalised to one full turn
    axis_x: np.ndarray       # image column of the rotation axis in every frame (full-res px)
    dy: np.ndarray           # vertical camera offset relative to frame 0 (px)
    theta_measured: float    # total rotation measured before normalisation (rad)
    n_frames: int
    width: int
    height: int
    scale: np.ndarray = None  # per-view scale factor (camera moving closer / farther)
    y_ref: float = 0.0        # row around which the scale is applied (head centre, frame 0)

    def __post_init__(self):
        if self.scale is None:
            self.scale = np.ones(self.n_frames)


def rotate_view(P: np.ndarray, phi: float) -> np.ndarray:
    """World coordinates (X right, Y down, Z depth) -> view rotated by phi around Y."""
    c, s = math.cos(phi), math.sin(phi)
    return np.stack([c * P[:, 0] + s * P[:, 2], P[:, 1], -s * P[:, 0] + c * P[:, 2]], axis=1)


def to_image(V: np.ndarray, traj: Trajectory, idx: int) -> np.ndarray:
    """World points (X, Y, Z) -> image coordinates of view idx (u, v, depth)."""
    P = rotate_view(V, traj.theta[idx])
    sc = traj.scale[idx]
    P[:, 0] = traj.axis_x[idx] + sc * P[:, 0]
    P[:, 1] = traj.dy[idx] + traj.y_ref + sc * (P[:, 1] - traj.y_ref)
    P[:, 2] *= sc
    return P


def from_image(P: np.ndarray, traj: Trajectory, idx: int) -> np.ndarray:
    """Inverse of to_image."""
    sc = traj.scale[idx]
    Q = np.empty_like(P)
    Q[:, 0] = (P[:, 0] - traj.axis_x[idx]) / sc
    Q[:, 1] = traj.y_ref + (P[:, 1] - traj.dy[idx] - traj.y_ref) / sc
    Q[:, 2] = P[:, 2] / sc
    return rotate_view(Q, -traj.theta[idx])


def project_uv(traj: Trajectory, idx: int, X, Y, Z):
    th = traj.theta[idx]
    sc = traj.scale[idx]
    u = traj.axis_x[idx] + sc * (math.cos(th) * X + math.sin(th) * Z)
    v = traj.dy[idx] + traj.y_ref + sc * (np.asarray(Y) - traj.y_ref)
    return u, v


def fit_rotation(flow: np.ndarray, mask: np.ndarray, r0: int, r1: int):
    """Estimate (Tx, dtheta) from the horizontal flow on a band of head rows.

    Orthographic model of a roughly cylindrical head: a point at distance u from the axis
    moves sideways at sqrt(R^2 - u^2) * dtheta, plus the camera translation Tx:
    flow_x = Tx - g * dtheta, with g = sqrt(R^2 - u^2).
    """
    gs, fs = [], []
    for row in range(r0, r1, 2):
        cols = np.nonzero(mask[row])[0]
        if len(cols) < 12:
            continue
        l, r = cols[0], cols[-1]
        c = 0.5 * (l + r)
        R = 0.5 * (r - l) + 0.5
        sel = cols[np.abs(cols - c) < 0.92 * R]
        g = np.sqrt(np.clip(1.0 - ((sel - c) / R) ** 2, 0, 1)) * R
        gs.append(g)
        fs.append(flow[row, sel, 0])
    if not gs:
        return 0.0, 0.0
    g = np.concatenate(gs)
    f = np.concatenate(fs)
    if len(g) < 50:
        return 0.0, 0.0
    A = np.stack([np.ones_like(g), g], axis=1)
    keep = np.ones(len(g), bool)
    sol = np.zeros(2)
    for _ in range(3):
        sol, *_ = np.linalg.lstsq(A[keep], f[keep], rcond=None)
        res = f - A @ sol
        mad = np.median(np.abs(res[keep] - np.median(res[keep]))) + 1e-6
        keep = np.abs(res) < 3.0 * 1.4826 * mad
        if keep.sum() < 50:
            break
    tx, k = float(sol[0]), float(sol[1])
    return tx, -k


@dataclass
class Normalization:
    """Per-frame transform (scale s + translation tx, ty in full-resolution px)."""
    s: np.ndarray
    tx: np.ndarray
    ty: np.ndarray
    sf: float      # full resolution / working resolution

    def matrix(self, i: int, small: bool = False) -> np.ndarray:
        k = self.sf if small else 1.0
        return np.array([[self.s[i], 0.0, self.tx[i] / k],
                         [0.0, self.s[i], self.ty[i] / k]], np.float32)


def compute_normalization(masks: list[np.ndarray], sf: float,
                          theta: np.ndarray) -> Normalization:
    """Measure head height (top -> neck), head top and horizontal centre in every frame,
    smooth them over time and compute the transform that makes them equal in all frames.

    The head height from the silhouette is reliable only in front and back views (in profile
    the silhouette 'neck' moves), so it is measured there and interpolated over time.
    Frames are only scaled down (s <= 1) so that no image content is lost."""
    N = len(masks)
    tops = np.zeros(N)
    heads = np.zeros(N)
    cx = np.zeros(N)
    for i, m in enumerate(masks):
        t, n = find_neck(m)
        tops[i], heads[i] = t, max(1, n - t)
        cols = np.nonzero(m[t:n].any(axis=0))[0]
        cx[i] = 0.5 * (cols[0] + cols[-1]) if len(cols) else m.shape[1] / 2
    win = max(5, (N // 15) | 1)
    smooth = lambda a: ndimage.uniform_filter1d(
        ndimage.median_filter(a, size=win, mode="nearest"), size=win, mode="nearest")
    tops_s, cx_s = smooth(tops), smooth(cx)
    anchor = np.abs(np.cos(theta)) > 0.85          # within ~30 degrees of front or back
    t = np.arange(N)
    if anchor.sum() >= 3:
        h_anchor = ndimage.median_filter(heads[anchor], size=min(win, anchor.sum()) | 1,
                                         mode="nearest")
        heads_s = smooth(np.interp(t, t[anchor], h_anchor))
    else:
        heads_s = smooth(heads)

    h_ref = heads_s.min()
    s = h_ref / heads_s
    top_ref = float(np.median(tops_s * s))
    cx_ref = masks[0].shape[1] / 2
    tx = (cx_ref - s * cx_s) * sf
    ty = (top_ref - s * tops_s) * sf
    return Normalization(s=s, tx=tx, ty=ty, sf=sf)


def estimate_trajectory(video: Path, seg: Segmenter) -> tuple[Trajectory, Normalization]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {video}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ws = WORK_WIDTH
    hs = int(round(H * ws / W))
    sf = W / ws

    grays, masks = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (ws, hs), interpolation=cv2.INTER_AREA)
        grays.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        masks.append(seg.mask(small))
    cap.release()
    N = len(grays)
    if N < 2:
        raise RuntimeError("The video has fewer than 2 frames")
    log(f"  {N} frames read ({W}x{H})")

    top0, neck0 = find_neck(masks[0])
    head_h = max(10, neck0 - top0)

    dtheta = np.zeros(N - 1)
    centers = np.zeros(N)
    tops = np.zeros(N)

    def head_center(m: np.ndarray) -> tuple[float, int]:
        t = head_top(m)
        r0, r1 = t + int(0.12 * head_h), t + int(0.75 * head_h)
        cs = []
        for row in range(r0, min(r1, m.shape[0]), 2):
            cols = np.nonzero(m[row])[0]
            if len(cols) >= 5:
                cs.append(0.5 * (cols[0] + cols[-1]))
        return (float(np.median(cs)) if cs else m.shape[1] / 2), t

    for i in range(N):
        centers[i], tops[i] = head_center(masks[i])

    for i in range(N - 1):
        flow = cv2.calcOpticalFlowFarneback(grays[i], grays[i + 1], None,
                                            0.5, 4, 15, 3, 5, 1.2, 0)
        t = int(tops[i])
        r0 = t + int(0.12 * head_h)
        r1 = min(hs - 1, t + int(0.75 * head_h))
        _, dtheta[i] = fit_rotation(flow, masks[i], r0, r1)

    total = float(np.sum(dtheta))
    log(f"  rotation measured by optical flow: {math.degrees(total):.1f} degrees")
    if abs(total) < math.pi:
        log("  WARNING: measured rotation < 180 degrees, the estimate may be inaccurate")
    sign = 1.0 if total >= 0 else -1.0
    # the rotation is monotonic: small backward steps caused by noise are discarded
    steps = np.clip(dtheta * sign, 0, None)
    theta = sign * np.concatenate([[0.0], np.cumsum(steps)])
    theta *= (2 * math.pi) / max(abs(theta[-1]), 1e-6)

    # normalisation: head at the same size and height in every frame
    norm = compute_normalization(masks, sf, theta)
    for i in range(N):
        Ms = norm.matrix(i, small=True)
        masks[i] = cv2.warpAffine(masks[i].astype(np.uint8), Ms, (ws, hs),
                                  flags=cv2.INTER_NEAREST).astype(bool)
        centers[i], tops[i] = head_center(masks[i])
    log(f"  frames normalised: scale {norm.s.min():.3f} to {norm.s.max():.3f}, "
        f"max vertical shift {np.abs(norm.ty).max():.0f} px")
    top0, neck0 = find_neck(masks[0])

    # horizontal axis and residual vertical offset from the normalised frames, smoothed
    # over time (refined later by silhouette consistency, see refine_views)
    win = max(3, (N // 25) | 1)
    smooth = lambda a: ndimage.uniform_filter1d(
        ndimage.median_filter(a, size=win, mode="nearest"), size=win, mode="nearest")
    traj = Trajectory(theta=theta, axis_x=smooth(centers) * sf, dy=smooth(tops - tops[0]) * sf,
                      theta_measured=total, n_frames=N, width=W, height=H,
                      y_ref=0.5 * (top0 + neck0) * sf)
    return traj, norm


def select_frames(traj: Trajectory, n: int) -> list[int]:
    N = traj.n_frames
    if N <= n:
        return list(range(N))
    ang = np.abs(traj.theta)
    chosen = []
    for t in np.arange(n) * (2 * math.pi / n):
        idx = int(np.argmin(np.abs(ang - t)))
        if idx not in chosen:
            chosen.append(idx)
    return chosen


def read_frames(video: Path, indices: list[int], norm: Normalization, seg: Segmenter):
    """Read and normalise the selected frames. Returns (frames, person masks, validity masks):
    validity is False where the normalised frame has no data from the video."""
    cap = cv2.VideoCapture(str(video))
    wanted = set(indices)
    frames, masks, valid = {}, {}, {}
    i = 0
    while wanted:
        ok, frame = cap.read()
        if not ok:
            break
        if i in wanted:
            h, w = frame.shape[:2]
            M = norm.matrix(i)
            m = seg.mask(frame).astype(np.uint8)
            frames[i] = cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
            masks[i] = cv2.warpAffine(m, M, (w, h), flags=cv2.INTER_NEAREST).astype(bool)
            v = cv2.warpAffine(np.ones((h, w), np.uint8), M, (w, h), flags=cv2.INTER_NEAREST)
            # the original video borders are not "background": a person touching them is cut off
            valid[i] = cv2.erode(v, np.ones((5, 5), np.uint8)).astype(bool)
            wanted.discard(i)
        i += 1
    cap.release()
    return frames, masks, valid


# --------------------------------------------------------------------------------------
# Frontal view and real scale
# --------------------------------------------------------------------------------------
def _face_mesh():
    return mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                           refine_landmarks=True, min_detection_confidence=0.5)


def analyze_faces(frames: dict[int, np.ndarray]) -> tuple[int | None, float | None]:
    """Find the most frontal frame and the interpupillary distance (px) in that frame."""
    best, best_score, best_ipd = None, 1e9, None
    with _face_mesh() as fm:
        for idx, img in frames.items():
            h, w = img.shape[:2]
            res = fm.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if not res.multi_face_landmarks:
                continue
            lm = res.multi_face_landmarks[0].landmark
            p = lambda k: np.array([lm[k].x * w, lm[k].y * h])
            eye_r, eye_l, nose = p(33), p(263), p(1)
            eye_d = np.linalg.norm(eye_l - eye_r)
            if eye_d < 1:
                continue
            score = abs((nose[0] - 0.5 * (eye_r[0] + eye_l[0])) / eye_d)
            if score < best_score:
                best_score, best = score, idx
                best_ipd = float(np.linalg.norm(p(468) - p(473)))
    return best, best_ipd


# --------------------------------------------------------------------------------------
# Visual hull (geometric method)
# --------------------------------------------------------------------------------------
@dataclass
class Grid:
    x0: float
    y0: float
    z0: float
    vs: float
    occ: np.ndarray          # (nY, nX, nZ) bool


def visual_hull(traj: Trajectory, masks: dict[int, np.ndarray], valid: dict[int, np.ndarray],
                y_top: float, y_cut: float, r_max: float, vs: float, tol: float) -> Grid:
    W, H = traj.width, traj.height
    xs = np.arange(-r_max, r_max + vs, vs)
    zs = xs.copy()
    ys = np.arange(y_top, y_cut + vs, vs)
    XX, ZZ = np.meshgrid(xs, zs, indexing="ij")
    XXf, ZZf = XX.ravel(), ZZ.ravel()
    nY, nXZ = len(ys), XX.size
    log(f"  grid {len(ys)} x {len(xs)} x {len(zs)} voxels ({nY * nXZ / 1e6:.1f} M)")

    valid_cnt = np.zeros((nY, nXZ), np.uint16)
    miss_cnt = np.zeros((nY, nXZ), np.uint16)
    for idx, m in masks.items():
        u, v = project_uv(traj, idx, XXf, ys, ZZf)
        ui = np.rint(u).astype(np.int64)
        vi = np.rint(v).astype(np.int64)
        u_ok = (ui >= 0) & (ui < W)
        v_ok = (vi >= 0) & (vi < H)
        vc, uc = np.clip(vi, 0, H - 1), np.clip(ui, 0, W - 1)
        inside = m[vc][:, uc]                            # (nY, nXZ)
        ok = valid[idx][vc][:, uc] & v_ok[:, None] & u_ok[None, :]
        valid_cnt += ok
        miss_cnt += ok & ~inside

    n = len(masks)
    # a voxel seen by few views is unconstrained: keep it only if at least half the views see it
    min_views = max(3, int(0.5 * n))
    occ = (valid_cnt >= min_views) & (miss_cnt <= np.floor(tol * valid_cnt))
    occ = occ.reshape(nY, len(xs), len(zs))

    # cleanup: morphological opening (removes thin sheets), keep the main section in every
    # horizontal slice (removes detached arms and fragments), main 3D component, fill cavities
    occ = ndimage.binary_opening(occ, structure=np.ones((3, 3, 3), bool))
    for iy in range(occ.shape[0]):
        lab2, n2 = ndimage.label(occ[iy])
        if n2 > 1:
            sizes = ndimage.sum(occ[iy], lab2, range(1, n2 + 1))
            occ[iy] = lab2 == (1 + int(np.argmax(sizes)))
    lab, nl = ndimage.label(occ)
    if nl > 1:
        sizes = ndimage.sum(occ, lab, range(1, nl + 1))
        occ = lab == (1 + int(np.argmax(sizes)))
    occ = ndimage.binary_fill_holes(occ)
    return Grid(x0=xs[0], y0=ys[0], z0=zs[0], vs=vs, occ=occ)


def trim_bust(g: Grid, theta_front: float, y_a: float, y_b: float) -> None:
    """Below the shoulder band [y_a, y_b], limit width and depth of the bust to the maximum
    measured in the band (removes the arms, which leave the frame in front views and are
    never carved). Modifies g.occ."""
    nY, nX, nZ = g.occ.shape
    ia = int(np.clip(round((y_a - g.y0) / g.vs), 0, nY - 1))
    iy0 = int(np.clip(round((y_b - g.y0) / g.vs), ia, nY - 1))
    X = g.x0 + np.arange(nX) * g.vs
    Z = g.z0 + np.arange(nZ) * g.vs
    XX, ZZ = np.meshgrid(X, Z, indexing="ij")
    c, s = math.cos(theta_front), math.sin(theta_front)
    Xf = c * XX + s * ZZ          # coordinates with the bust facing forward
    Zf = -s * XX + c * ZZ
    ref = g.occ[ia:iy0 + 1].any(axis=0)
    if not ref.any():
        return
    x_min, x_max = Xf[ref].min(), Xf[ref].max()
    z_min, z_max = Zf[ref].min(), Zf[ref].max()
    mx = 0.03 * (x_max - x_min)
    mz = 0.08 * (z_max - z_min)
    box = (Xf >= x_min - mx) & (Xf <= x_max + mx) & (Zf >= z_min - mz) & (Zf <= z_max + mz)
    g.occ[iy0:] &= box[None]


def hull_silhouette(g: Grid, traj: Trajectory, idx: int) -> np.ndarray:
    """Project the occupied voxels into view idx (to measure consistency with the mask)."""
    iy, ix, iz = np.nonzero(g.occ)
    u, v = project_uv(traj, idx, g.x0 + ix * g.vs, g.y0 + iy * g.vs, g.z0 + iz * g.vs)
    ui, vi = np.rint(u).astype(int), np.rint(v).astype(int)
    ok = (ui >= 0) & (ui < traj.width) & (vi >= 0) & (vi < traj.height)
    img = np.zeros((traj.height, traj.width), np.uint8)
    img[vi[ok], ui[ok]] = 1
    k = int(math.ceil(g.vs)) + 1
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    return img.astype(bool)


def refine_views(g: Grid, traj: Trajectory, masks_raw: dict[int, np.ndarray],
                 valid: dict[int, np.ndarray], y_cut: float) -> float:
    """For every view, find the correction (angle, dx, dy, scale) that maximises the IoU
    between the projected hull silhouette and the real mask. Modifies traj in place and
    returns the mean IoU."""
    occ = g.occ[::2, ::2, ::2]
    surf = occ & ~ndimage.binary_erosion(occ)
    iy, ix, iz = np.nonzero(surf)
    vs2 = g.vs * 2
    X = g.x0 + ix * vs2
    Y = g.y0 + iy * vs2
    Z = g.z0 + iz * vs2
    s = 0.5                                   # comparison at half resolution
    Hs, Ws = int(traj.height * s), int(traj.width * s)
    k = max(3, int(math.ceil(vs2 * s)) + 1)
    ker = np.ones((k, k), np.uint8)

    def silhouette(th: float, ax: float, dy: float, sc: float) -> np.ndarray:
        u = (ax + sc * (math.cos(th) * X + math.sin(th) * Z)) * s
        v = (dy + traj.y_ref + sc * (Y - traj.y_ref)) * s
        ui, vi = np.rint(u).astype(int), np.rint(v).astype(int)
        ok = (ui >= 0) & (ui < Ws) & (vi >= 0) & (vi < Hs)
        img = np.zeros((Hs, Ws), np.uint8)
        img[vi[ok], ui[ok]] = 1
        return cv2.morphologyEx(img, cv2.MORPH_CLOSE, ker).astype(bool)

    corr = {}
    ious = []
    for idx, m in masks_raw.items():
        valm = cv2.resize(valid[idx].astype(np.uint8), (Ws, Hs),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
        ref = cv2.resize(m.astype(np.uint8), (Ws, Hs),
                         interpolation=cv2.INTER_NEAREST).astype(bool) & valm

        def iou(p):
            sil = silhouette(*p) & valm
            # the hull does not exist below the cut: compare the mask only above it
            v_cut = p[2] + traj.y_ref + p[3] * (y_cut - traj.y_ref)
            r = int(np.clip(v_cut * s, -1, Hs - 1)) + 1
            return (sil[:r] & ref[:r]).sum() / max(1, (sil[:r] | ref[:r]).sum())

        p = [traj.theta[idx], traj.axis_x[idx], traj.dy[idx], traj.scale[idx]]
        best = iou(p)
        for step in (1.0, 0.4):
            grids = [(0, np.radians(np.arange(-6, 6.1, 1.5)) * step),
                     (1, np.arange(-24, 24.1, 3.0) * step),
                     (2, np.arange(-12, 12.1, 3.0) * step),
                     (3, np.arange(-0.08, 0.081, 0.02) * step)]
            for j, deltas in grids:
                base = p[j]
                for d in deltas:
                    q = list(p)
                    q[j] = base + d
                    val = iou(q)
                    if val > best:
                        best, p = val, q
        corr[idx] = p
        ious.append(best)

    # apply the corrections, smoothed between neighbouring views (reduces isolated errors)
    order = sorted(corr)
    fields = [traj.theta, traj.axis_x, traj.dy, traj.scale]
    for j in range(4):
        new = np.array([corr[i][j] for i in order])
        old = np.array([fields[j][i] for i in order])
        delta = ndimage.median_filter(new - old, size=3, mode="nearest")
        for i, d in zip(order, delta):
            fields[j][i] += d
    return float(np.mean(ious))


def mesh_from_grid(g: Grid, y_cut: float) -> trimesh.Trimesh:
    occ = g.occ.copy()
    cut_i = int(math.floor((y_cut - g.y0) / g.vs))
    occ[cut_i + 1:] = False
    lab, nl = ndimage.label(occ)
    if nl > 1:
        sizes = ndimage.sum(occ, lab, range(1, nl + 1))
        occ = lab == (1 + int(np.argmax(sizes)))
    vol = np.pad(occ.astype(np.float32), 2)
    vol = ndimage.gaussian_filter(vol, sigma=1.2)
    vol[cut_i + 3:] = 0.0          # restore a sharp cut at the base
    verts, faces, _, _ = marching_cubes(vol, level=0.5, allow_degenerate=False)
    verts -= 2.0
    Y = g.y0 + verts[:, 0] * g.vs
    X = g.x0 + verts[:, 1] * g.vs
    Z = g.z0 + verts[:, 2] * g.vs
    mesh = trimesh.Trimesh(vertices=np.stack([X, Y, Z], axis=1), faces=faces, process=True)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=-0.53, iterations=15)
    mesh.fix_normals()
    return mesh


# --------------------------------------------------------------------------------------
# Face detail for the geometric method: MediaPipe Face Mesh carved into the visual hull
# --------------------------------------------------------------------------------------
# nose midline (root -> base): always well defined in the hull profile, while forehead and
# chin can be covered by hair or beard
NOSE_MIDLINE = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2]

# face contour: these landmarks "slide" when the head turns, they are not triangulated
OVAL_IDX = sorted({i for e in mp.solutions.face_mesh.FACEMESH_FACE_OVAL for i in e})


def landmarks_2d(fm, img: np.ndarray) -> np.ndarray | None:
    """478 landmarks (u, v, z) in pixels for an image, or None."""
    h, w = img.shape[:2]
    res = fm.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not res.multi_face_landmarks:
        return None
    lm = res.multi_face_landmarks[0].landmark
    return np.array([[p.x * w, p.y * h, p.z * w] for p in lm])


def triangulate_face(traj: Trajectory, frames: dict[int, np.ndarray], idx_front: int,
                     max_degrees: float = 50.0):
    """3D position (world coordinates) of the face landmarks, triangulated from several views.

    In every view (orthographic model): u - ax = sc * (cos(th) X + sin(th) Z), so with at least
    2-3 views at different angles X and Z follow by least squares.
    Returns (points (478,3), valid (478,), frontal landmarks, number of views) or None.
    """
    th_f = traj.theta[idx_front]
    obs = []
    with _face_mesh() as fm:
        for idx in sorted(frames):
            dth = (traj.theta[idx] - th_f + math.pi) % (2 * math.pi) - math.pi
            if abs(math.degrees(dth)) > max_degrees:
                continue
            lm = landmarks_2d(fm, frames[idx])
            if lm is not None:
                obs.append((idx, lm))
    lm_front = next((lm for i, lm in obs if i == idx_front), None)
    if lm_front is None or len(obs) < 3:
        return None

    I = np.array([i for i, _ in obs])
    L = np.stack([lm for _, lm in obs])                       # (views, 478, 3)
    th = traj.theta[I]
    sc = traj.scale[I]
    A = np.stack([np.cos(th), np.sin(th)], axis=1)
    deg = np.degrees((th - th_f + math.pi) % (2 * math.pi) - math.pi)
    n = L.shape[1]
    pts = np.zeros((n, 3))
    valid = np.zeros(n, bool)
    for k in range(n):
        b = (L[:, k, 0] - traj.axis_x[I]) / sc
        y = traj.y_ref + (L[:, k, 1] - traj.dy[I] - traj.y_ref) / sc
        keep = np.ones(len(I), bool)
        sol = None
        for _ in range(4):
            if keep.sum() < 3 or np.ptp(deg[keep]) < 20:
                sol = None
                break
            sol, *_ = np.linalg.lstsq(A[keep], b[keep], rcond=None)
            res = np.abs(A @ sol - b)
            new = res < max(2.0, 2.5 * np.median(res[keep]))
            if (new == keep).all():
                break
            keep = new
        if sol is not None and keep.sum() >= 3 and np.ptp(deg[keep]) >= 20:
            pts[k] = [sol[0], np.median(y[keep]), sol[1]]
            valid[k] = True
    return pts, valid, lm_front, len(obs)


def _to_map(values: np.ndarray, vv: np.ndarray, uu: np.ndarray, H: int, W: int) -> np.ndarray:
    m = np.zeros((H, W))
    m[vv, uu] = values
    return m


def carve_face(g: Grid, mesh_px: trimesh.Trimesh, traj: Trajectory, idx: int,
               frames: dict[int, np.ndarray]) -> bool:
    """Carve into the volume the face details (eyes, nose, mouth) that the visual hull cannot see.

    The face shape comes from the MediaPipe mesh of the frontal frame; its depth scale is
    calibrated on landmarks triangulated from several views, and its absolute depth on the
    nose profile of the hull. Modifies g.occ; returns True if the face was applied."""
    from scipy.interpolate import CloughTocher2DInterpolator

    tri = triangulate_face(traj, frames, idx)
    if tri is None:
        log("  face cannot be triangulated (too few face views): no face detail applied")
        return False
    pts, valid, lm_f, n_views = tri
    use = valid.copy()
    use[OVAL_IDX] = False
    use[468:] = False          # irises: unreliable depth
    if use.sum() < 100:
        log("  too few face points triangulated: no face detail applied")
        return False

    H, W = traj.height, traj.width
    th = traj.theta[idx]
    P = to_image(mesh_px.vertices, traj, idx)
    Nv = rotate_view(np.asarray(mesh_px.vertex_normals), th)
    _, hit, zbuf = rasterize(P, Nv, mesh_px.faces, H, W)

    # smooth MediaPipe shape calibrated on the multi-view triangulation:
    #   d = s * z_mp + o + a * u + b * v   (depth scale + tilt)
    d_tri = to_image(pts[use], traj, idx)[:, 2]
    xy = lm_f[use, :2]
    c0 = xy.mean(axis=0)
    r0 = float(np.ptp(xy[:, 0])) / 2

    def design(z, uv):
        a = (uv[:, 0] - c0[0]) / r0
        b = (uv[:, 1] - c0[1]) / r0
        return np.stack([z, np.ones_like(a), a, b], axis=1)

    A = design(lm_f[use, 2], xy)
    keep = np.ones(len(d_tri), bool)
    for _ in range(5):
        coef, *_ = np.linalg.lstsq(A[keep], d_tri[keep], rcond=None)
        res = np.abs(A @ coef - d_tri)
        keep = res < max(2.0, 2.5 * np.median(res[keep]))
    coef[0] = float(np.clip(coef[0], 1.0, 3.0))   # MediaPipe flattens faces, never exaggerates

    base = np.arange(468)
    xy_all = lm_f[base, :2]
    d_all = design(lm_f[base, 2], xy_all) @ coef

    # absolute depth: the nose midline must match the hull profile, which the side
    # silhouettes define accurately
    ui = np.clip(np.rint(xy_all[:, 0]).astype(int), 0, W - 1)
    vi = np.clip(np.rint(xy_all[:, 1]).astype(int), 0, H - 1)
    zh = zbuf[vi, ui]
    mid = np.zeros(468, bool)
    mid[NOSE_MIDLINE] = True
    ok = np.isfinite(zh) & mid
    shift = -float(np.median(d_all[ok] - zh[ok])) if ok.sum() >= 5 else 0.0
    d_all = d_all + shift
    log(f"  face: {int(use.sum())} points triangulated from {n_views} views, "
        f"MediaPipe depth x{coef[0]:.2f}, residual {np.median(res[keep]):.1f} px, "
        f"profile alignment {shift:+.1f} px")

    # region = the whole face oval, with a weight fading towards the border
    hull_pts = cv2.convexHull(xy_all.astype(np.float32)).astype(np.int32)
    region = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(region, hull_pts, 1)
    region &= hit.astype(np.uint8)
    width = float(np.ptp(xy_all[:, 0]))
    dist = cv2.distanceTransform(region, cv2.DIST_L2, 5)
    w = np.clip(dist / (0.2 * width), 0, 1)
    w = w * w * (3 - 2 * w)

    vv, uu = np.nonzero(region)
    zf = CloughTocher2DInterpolator(xy_all, d_all)(uu, vv)
    good = np.isfinite(zf)
    vv, uu, zf = vv[good], uu[good], zf[good]
    # new front surface: between the hull surface and the face surface (weight w).
    # Carve up to 0.25 x face width, add at most 0.04 x face width.
    offset = np.clip(zf - zbuf[vv, uu], -0.04 * width, 0.25 * width) * w[vv, uu]
    offset = cv2.GaussianBlur(_to_map(offset, vv, uu, H, W), (0, 0), 1.5)[vv, uu]
    target = np.full((H, W), np.nan)
    target[vv, uu] = zbuf[vv, uu] + offset
    zfront = np.where(np.isfinite(zbuf), zbuf, np.nan)

    # carve the volume slice by slice (v depends only on Y; u, d only on X, Z)
    nY, nX, nZ = g.occ.shape
    X = g.x0 + np.arange(nX) * g.vs
    Z = g.z0 + np.arange(nZ) * g.vs
    XX, ZZ = np.meshgrid(X, Z, indexing="ij")
    c, sn, sc = math.cos(th), math.sin(th), traj.scale[idx]
    U = traj.axis_x[idx] + sc * (c * XX + sn * ZZ)
    D = sc * (-sn * XX + c * ZZ)
    Ui = np.rint(U).astype(int)
    u_ok = (Ui >= 0) & (Ui < W)
    Uc = np.clip(Ui, 0, W - 1)
    removed = added = 0
    with np.errstate(invalid="ignore"):
        for iy in range(nY):
            Y = g.y0 + iy * g.vs
            v = int(round(traj.dy[idx] + traj.y_ref + sc * (Y - traj.y_ref)))
            if v < 0 or v >= H:
                continue
            row = target[v]
            if not np.isfinite(row).any():
                continue
            t_r = row[Uc]
            z_r = zfront[v][Uc]
            inside = u_ok & np.isfinite(t_r)
            carve = inside & (D < t_r) & g.occ[iy]
            # fill: between the new surface (further forward) and the hull surface
            fill = inside & (t_r < z_r) & (D >= t_r) & (D <= z_r + g.vs) & ~g.occ[iy]
            removed += int(carve.sum())
            added += int(fill.sum())
            g.occ[iy] = (g.occ[iy] & ~carve) | fill
    log(f"  face carved: {removed} voxels removed, {added} added")
    return True


# --------------------------------------------------------------------------------------
# AI method: Hunyuan3D-2mv (Tencent, non-commercial license) from 4 views of the video
# --------------------------------------------------------------------------------------
def select_ai_views(traj: Trajectory, indices: list[int], idx_front: int) -> dict[str, int]:
    """Frames closest to front, +90, back, +270 degrees (order expected by Hunyuan3D-2mv)."""
    sign = 1.0 if traj.theta[-1] >= 0 else -1.0
    th_f = traj.theta[idx_front]
    views = {}
    for name, degrees in (("front", 0), ("left", 90), ("back", 180), ("right", 270)):
        target = th_f + sign * math.radians(degrees)
        d = np.abs((traj.theta[indices] - target + math.pi) % (2 * math.pi) - math.pi)
        views[name] = indices[int(np.argmin(d))]
    return views


def _point_silhouette(P: np.ndarray, H: int, W: int, s: float = 0.5) -> np.ndarray:
    Hs, Ws = int(H * s), int(W * s)
    ui = np.rint(P[:, 0] * s).astype(int)
    vi = np.rint(P[:, 1] * s).astype(int)
    ok = (ui >= 0) & (ui < Ws) & (vi >= 0) & (vi < Hs)
    img = np.zeros((Hs, Ws), np.uint8)
    img[vi[ok], ui[ok]] = 1
    return cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)


def _view_iou(P: np.ndarray, mask: np.ndarray, valid: np.ndarray, v_cut: float) -> float:
    H, W = mask.shape
    sil = _point_silhouette(P, H, W)
    size = (sil.shape[1], sil.shape[0])
    ref = cv2.resize((mask & valid).astype(np.uint8), size,
                     interpolation=cv2.INTER_NEAREST).astype(bool)
    val = cv2.resize(valid.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    r = int(np.clip(v_cut * 0.5, 0, sil.shape[0]))
    sil, ref = sil[:r] & val[:r], ref[:r]
    return float((sil & ref).sum() / max(1, (sil | ref).sum()))


def align_ai_mesh(points: np.ndarray, traj: Trajectory, idx_front: int,
                  masks: dict[int, np.ndarray], valid: dict[int, np.ndarray], y_cut: float):
    """Bring the generated mesh (Hunyuan coordinates: Y up, front towards +Z) into world
    coordinates, aligning it to the real silhouettes (scale and position on the frontal view).
    Hunyuan3D already orients the mesh like the "front" view, so no rotation is searched;
    the mirrored version is also tested and the one most consistent with the video is kept.
    Returns a function mapping Hunyuan vertices -> world coordinates, the mirror flag, the IoU."""
    base = np.stack([points[:, 0], -points[:, 1], -points[:, 2]], axis=1)  # rotation, not mirror
    m_f, val_f = masks[idx_front], valid[idx_front]
    v_cut_f = project_uv(traj, idx_front, 0.0, y_cut, 0.0)[1]
    top = np.nonzero((m_f & val_f).any(axis=1))[0][0]
    mask_h = v_cut_f - top
    check = sorted(masks)[:: max(1, len(masks) // 12)]

    def transform(V, mirror, s, tx, ty):
        Q = V.copy()
        if mirror:
            Q[:, 0] *= -1
        return np.stack([s * Q[:, 0] + tx, s * Q[:, 1] + ty, s * Q[:, 2]], axis=1)

    def fit_front(mirror):
        Q = transform(base, mirror, 1.0, 0.0, 0.0)
        s = mask_h / np.ptp(Q[:, 1])
        ty = top - s * Q[:, 1].min()
        # horizontal centre from the upper part (head), less sensitive to cut-off shoulders
        head_cols = np.nonzero((m_f & val_f)[top:int(top + 0.3 * mask_h)].any(axis=0))[0]
        sel = s * Q[:, 1] + ty < top + 0.3 * mask_h
        tx = 0.5 * (head_cols[0] + head_cols[-1]) - s * 0.5 * (Q[sel, 0].min() + Q[sel, 0].max())
        p = [s, tx, ty]
        f = lambda q: _view_iou(transform(base, mirror, *q), m_f, val_f, v_cut_f)
        best = f(p)
        for step in (1.0, 0.4):
            for j, deltas in ((0, np.array([-0.06, -0.03, 0.03, 0.06]) * p[0]),
                              (1, np.array([-12, -6, 6, 12.0])), (2, np.array([-12, -6, 6, 12.0]))):
                base_v = p[j]
                for dd in deltas * step:
                    q = list(p)
                    q[j] = base_v + dd
                    val = f(q)
                    if val > best:
                        best, p = val, q
        return p

    def to_world(V, mirror, p):
        return from_image(transform(V, mirror, *p), traj, idx_front)

    results = []
    for mirror in (False, True):
        p = fit_front(mirror)
        Vw = to_world(base, mirror, p)
        ious = [_view_iou(to_image(Vw, traj, i), masks[i], valid[i],
                          project_uv(traj, i, 0.0, y_cut, 0.0)[1]) for i in check]
        results.append((float(np.mean(ious)), mirror, p))
    iou, mirror, p = max(results, key=lambda r: r[0])
    log(f"  alignment to the real silhouettes: mean IoU {iou:.3f} (mirrored={mirror})")

    def transform_vertices(V):
        Vb = np.stack([V[:, 0], -V[:, 1], -V[:, 2]], axis=1)
        return to_world(Vb, mirror, p)

    return transform_vertices, mirror, iou


def simplify_watertight(mesh: trimesh.Trimesh, max_faces: int) -> trimesh.Trimesh | None:
    """Reduce the triangle count while preserving topology (the surface stays closed and
    printable). Returns None if the result is not watertight."""
    try:
        import pymeshlab
        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(mesh.vertices, np.float64),
                                   face_matrix=np.asarray(mesh.faces, np.int32)))
        ms.meshing_decimation_quadric_edge_collapse(
            targetfacenum=max_faces, preservetopology=True, preserveboundary=True,
            preservenormal=True, qualitythr=0.3, planarquadric=True)
        r = ms.current_mesh()
        reduced = trimesh.Trimesh(r.vertex_matrix(), r.face_matrix(), process=True)
    except Exception as e:
        log(f"  MeshLab simplification failed ({type(e).__name__}: {e})")
        return None
    return reduced if reduced.is_watertight or not mesh.is_watertight else None


def generate_ai_mesh(traj: Trajectory, indices: list[int], idx_front: int,
                     frames: dict[int, np.ndarray], masks: dict[int, np.ndarray],
                     valid: dict[int, np.ndarray], y_cut: float, cfg: dict,
                     out_dir: Path) -> trimesh.Trimesh:
    import torch
    from PIL import Image
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    views = select_ai_views(traj, indices, idx_front)
    imgs = {}
    for name, i in views.items():
        v_cut = int(np.clip(round(project_uv(traj, i, 0.0, y_cut, 0.0)[1]), 1, traj.height))
        img = cv2.cvtColor(frames[i][:v_cut], cv2.COLOR_BGR2RGB)
        alpha = ((masks[i] & valid[i])[:v_cut] * 255).astype(np.uint8)
        imgs[name] = Image.fromarray(np.dstack([img, alpha]))
        imgs[name].save(out_dir / f"ai_view_{name}.png")
        log(f"  {name} view: frame {i} "
            f"({math.degrees(abs(traj.theta[i] - traj.theta[idx_front])):.0f} degrees)")

    if not torch.cuda.is_available():
        log("  WARNING: no CUDA GPU available, generation on CPU will be very slow")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"  loading {cfg['ai_model']} (the first run downloads the weights, several GB)...")
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        cfg["ai_model"], subfolder=cfg["ai_model_subfolder"], variant="fp16", device=device)
    log(f"  generating ({cfg['ai_steps']} steps, resolution {cfg['ai_resolution']})...")
    mesh = pipe(image=imgs, num_inference_steps=int(cfg["ai_steps"]),
                octree_resolution=int(cfg["ai_resolution"]), num_chunks=20000,
                guidance_scale=float(cfg["ai_guidance_scale"]),
                generator=torch.manual_seed(int(cfg["ai_seed"])), output_type="trimesh",
                enable_pbar=True)[0]
    del pipe
    if device == "cuda":
        torch.cuda.empty_cache()

    mesh = trimesh.Trimesh(vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.faces),
                           process=True)
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        mesh = max(parts, key=lambda m: len(m.faces))

    samples, _ = trimesh.sample.sample_surface(mesh, 40000, seed=0)
    transform, mirror, _ = align_ai_mesh(np.asarray(samples), traj, idx_front, masks, valid, y_cut)
    faces = np.asarray(mesh.faces)
    if mirror:
        faces = faces[:, ::-1]
    mesh = trimesh.Trimesh(vertices=transform(np.asarray(mesh.vertices)), faces=faces, process=True)
    mesh.export(out_dir / "ai_raw_mesh.ply")

    # flat base: cut just above the lowest point, and close it
    y_base = mesh.vertices[:, 1].max() - float(cfg["base_cut_fraction"]) * np.ptp(mesh.vertices[:, 1])
    try:
        cut = trimesh.intersections.slice_mesh_plane(
            mesh, plane_normal=[0, -1, 0], plane_origin=[0, y_base, 0], cap=True)
        if len(cut.faces) > 0 and cut.is_watertight:
            mesh = cut
        else:
            log("  base cut not closed: keeping the base generated by the AI")
    except Exception as e:
        log(f"  base cut failed ({type(e).__name__}: {e}): keeping the base generated by the AI")

    max_faces = int(cfg["max_triangles"])
    if len(mesh.faces) > max_faces:
        reduced = simplify_watertight(mesh, max_faces)
        if reduced is not None:
            mesh = reduced
        else:
            log(f"  simplification would open the surface: keeping the full mesh "
                f"({len(mesh.faces)} triangles)")
    if not mesh.is_watertight:
        trimesh.repair.fill_holes(mesh)
    mesh.fix_normals()
    return mesh


# --------------------------------------------------------------------------------------
# Rendering (orthographic z-buffer rasterizer in numpy)
# --------------------------------------------------------------------------------------
def rasterize(P: np.ndarray, N: np.ndarray, faces: np.ndarray, H: int, W: int,
              color=(0.80, 0.82, 0.86), background=(255, 255, 255)):
    """P: vertices in (u, v, depth) coordinates; N: normals in the same coordinates.
    Returns (shaded BGR image, coverage mask, depth buffer)."""
    tri = P[faces]
    x, y, z = tri[:, :, 0], tri[:, :, 1], tri[:, :, 2]
    x0 = np.floor(x.min(1)).astype(np.int64)
    x1 = np.ceil(x.max(1)).astype(np.int64)
    y0 = np.floor(y.min(1)).astype(np.int64)
    y1 = np.ceil(y.max(1)).astype(np.int64)
    area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    keep = (x1 >= 0) & (x0 < W) & (y1 >= 0) & (y0 < H) & (np.abs(area) > 1e-9)
    size = np.maximum(x1 - x0, y1 - y0) + 1

    zbuf = np.full(H * W, np.inf)
    fbuf = np.full(H * W, -1, np.int64)
    bbuf = np.zeros((H * W, 3))

    prev = 0
    for s in [2, 3, 4, 6, 8, 12, 16, 24, 32, 64, 128, 256, 512, 1024, 4096]:
        idx_all = np.nonzero(keep & (size <= s) & (size > prev))[0]
        prev = s
        if len(idx_all) == 0:
            continue
        oy, ox = np.mgrid[0:s, 0:s]
        ox, oy = ox.ravel(), oy.ravel()
        chunk = max(1, 4_000_000 // (s * s))
        for k in range(0, len(idx_all), chunk):
            f = idx_all[k:k + chunk]
            px = x0[f, None] + ox[None, :]
            py = y0[f, None] + oy[None, :]
            ax_, ay_ = x[f, 0, None], y[f, 0, None]
            bx_, by_ = x[f, 1, None], y[f, 1, None]
            cx_, cy_ = x[f, 2, None], y[f, 2, None]
            a = area[f, None]
            w0 = ((bx_ - px) * (cy_ - py) - (cx_ - px) * (by_ - py)) / a
            w1 = ((cx_ - px) * (ay_ - py) - (ax_ - px) * (cy_ - py)) / a
            w2 = 1.0 - w0 - w1
            ins = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6) & \
                  (px >= 0) & (px < W) & (py >= 0) & (py < H)
            if not ins.any():
                continue
            fi = np.broadcast_to(f[:, None], px.shape)[ins]
            d = (w0 * z[f, 0, None] + w1 * z[f, 1, None] + w2 * z[f, 2, None])[ins]
            pix = (py * W + px)[ins]
            ww = np.stack([w0[ins], w1[ins], w2[ins]], axis=1)
            order = np.lexsort((d, pix))
            ps = pix[order]
            first = np.concatenate([[True], ps[1:] != ps[:-1]])
            take = order[first]
            p = pix[take]
            better = d[take] < zbuf[p]
            p, take = p[better], take[better]
            zbuf[p] = d[take]
            fbuf[p] = fi[take]
            bbuf[p] = ww[take]

    hit = fbuf >= 0
    img = np.empty((H * W, 3), np.float64)
    img[:] = np.array(background, float)[::-1] / 255.0
    if hit.any():
        fh = faces[fbuf[hit]]
        b = bbuf[hit]
        n = (N[fh[:, 0]] * b[:, 0:1] + N[fh[:, 1]] * b[:, 1:2] + N[fh[:, 2]] * b[:, 2:3])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        n[n[:, 2] > 0] *= -1  # facing the camera
        light = np.array([-0.35, -0.45, -1.0])
        light /= np.linalg.norm(light)
        diff = np.clip(n @ light, 0, 1)
        half = light + np.array([0, 0, -1.0])
        half /= np.linalg.norm(half)
        spec = np.clip(n @ half, 0, 1) ** 40
        col = np.array(color)[::-1]
        shade = (0.22 + 0.70 * diff)[:, None] * col[None, :] + 0.18 * spec[:, None]
        img[hit] = np.clip(shade, 0, 1)
    img = (img.reshape(H, W, 3) * 255).astype(np.uint8)
    return img, hit.reshape(H, W), zbuf.reshape(H, W)


def label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    scale = max(0.5, img.shape[1] / 700)
    th = max(1, int(round(scale * 2)))
    (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    cv2.rectangle(out, (0, 0), (tw + 16, tht + 16), (255, 255, 255), -1)
    cv2.putText(out, text, (8, tht + 8), cv2.FONT_HERSHEY_SIMPLEX, scale, (30, 30, 30), th,
                cv2.LINE_AA)
    return out


def comparison_image(mesh_px: trimesh.Trimesh, traj: Trajectory, idx: int,
                     photo: np.ndarray, y_top: float, y_cut: float) -> np.ndarray:
    H, W = traj.height, traj.width
    P = to_image(mesh_px.vertices, traj, idx)
    Nv = rotate_view(np.asarray(mesh_px.vertex_normals), traj.theta[idx])
    render, hit, _ = rasterize(P, Nv, mesh_px.faces, H, W)

    over = photo.copy()
    tint = over.copy()
    tint[hit] = (0.45 * tint[hit] + 0.55 * np.array([90, 200, 90])).astype(np.uint8)
    over = cv2.addWeighted(over, 0.4, tint, 0.6, 0)
    cnts, _ = cv2.findContours(hit.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(over, cnts, -1, (0, 160, 0), 2, cv2.LINE_AA)

    _, (v_top, v_cut) = project_uv(traj, idx, 0.0, np.array([y_top, y_cut]), 0.0)
    r0 = int(max(0, v_top - 0.04 * H))
    r1 = int(min(H, v_cut + 0.04 * H))
    panels = [label(photo[r0:r1], "Photo"), label(render[r0:r1], "STL"),
              label(over[r0:r1], "Overlay")]
    sep = np.full((r1 - r0, 8, 3), 255, np.uint8)
    return np.hstack([panels[0], sep, panels[1], sep, panels[2]])


def panorama_image(mesh_px: trimesh.Trimesh, theta_front: float, n_views: int = 8,
                   height: int = 700) -> np.ndarray:
    V = mesh_px.vertices
    Nv0 = np.asarray(mesh_px.vertex_normals)
    radius = np.linalg.norm(V[:, [0, 2]], axis=1).max()
    ymin, ymax = V[:, 1].min(), V[:, 1].max()
    scale = (height * 0.9) / (ymax - ymin)
    side = int(math.ceil(2 * radius * scale * 1.05))
    panels = []
    for k in range(n_views):
        degrees = k * 360.0 / n_views
        phi = theta_front + math.radians(degrees)
        P = rotate_view(V, phi) * scale
        P[:, 0] += side / 2
        P[:, 1] += -ymin * scale + height * 0.05
        img, _, _ = rasterize(P, rotate_view(Nv0, phi), mesh_px.faces, height, side,
                              background=(245, 245, 245))
        name = {0: "front", 180: "back"}.get(int(degrees), "")
        panels.append(label(img, f"{degrees:.0f} deg {name}".strip()))
    return np.hstack(panels)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def ensure_ai_environment(cfg: dict) -> int | None:
    """The "ai" method needs PyTorch and Hunyuan3D, installed in the environment given by
    "ai_python". If the script was started from another environment, it relaunches itself
    with that one. Returns the exit code of the relaunch, or None if the current environment
    is fine."""
    import importlib.util
    if importlib.util.find_spec("torch") and importlib.util.find_spec("hy3dgen"):
        return None
    ai_python = Path(os.path.expandvars(str(cfg["ai_python"])))
    if ai_python.exists() and Path(sys.executable).resolve() != ai_python.resolve():
        import subprocess
        log(f"PyTorch/Hunyuan3D not found in this environment ({sys.executable}).")
        log(f"Relaunching with {ai_python}")
        return subprocess.call([str(ai_python), str(Path(__file__).resolve()), *sys.argv[1:]])
    raise RuntimeError(
        "The 'ai' method needs PyTorch with CUDA and Hunyuan3D (see README.md), installed in "
        f"the environment set by \"ai_python\" ({ai_python}). "
        "Alternatively set \"method\": \"geometric\" in the config.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    args = ap.parse_args()

    cfg = load_config(Path(args.config).resolve())
    if cfg["method"] == "ai":
        code = ensure_ai_environment(cfg)
        if code is not None:
            return code
    video: Path = cfg["video"]
    out_dir = Path(cfg["output_dir"])
    if not out_dir.is_absolute():
        out_dir = cfg["config_dir"] / out_dir
    out_dir = out_dir / video.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"Video: {video}")
    log(f"Output: {out_dir}")

    seg = Segmenter(float(cfg["segmentation_threshold"]))
    try:
        log("[1/5] Estimating rotation and camera motion...")
        traj, norm = estimate_trajectory(video, seg)

        log(f"[2/5] Extracting {cfg['num_frames']} frames...")
        indices = select_frames(traj, int(cfg["num_frames"]))
        frames, masks_raw, valid = read_frames(video, indices, norm, seg)
        indices = [i for i in indices if i in frames]
        log(f"  {len(indices)} frames extracted and normalised (same head size and height)")
    finally:
        seg.close()

    if cfg["save_frames"]:
        frame_dir = out_dir / "frames"
        frame_dir.mkdir(exist_ok=True)
        for old in frame_dir.glob("*.jpg"):
            old.unlink()
        for k, i in enumerate(indices):
            deg = abs(math.degrees(traj.theta[i]))
            cv2.imwrite(str(frame_dir / f"{k:02d}_frame{i:04d}_{deg:05.1f}deg.jpg"), frames[i])

    idx_front, ipd_px = analyze_faces(frames)
    if idx_front is None:
        idx_front = indices[0]
        log("  no face detected: using the first frame as the frontal view")
    log(f"  frontal view: frame {idx_front} ({math.degrees(traj.theta[idx_front]):.1f} degrees)")

    # vertical limits, in frame-0 coordinates
    top_f, neck_f = find_neck(masks_raw[idx_front])
    head_h = neck_f - top_f
    y_top = min(head_top(masks_raw[i]) - traj.dy[i] for i in indices) - 0.03 * traj.height
    y_cut = neck_f + float(cfg["chest_factor"]) * head_h - traj.dy[idx_front]

    def last_valid_row(i: int) -> int:
        rows = np.nonzero(valid[i][:, traj.width // 2])[0]
        return int(rows[-1]) if len(rows) else traj.height - 1

    y_bottom_valid = min(last_valid_row(i) - traj.dy[i] for i in indices) - 4
    if y_cut > y_bottom_valid:
        log("  the chest leaves the frame: cutting at the bottom edge of the video")
        y_cut = y_bottom_valid
    y_top = max(y_top, -traj.dy.max() - 2)

    if cfg["method"] == "ai":
        log("[3/5] AI generation (Hunyuan3D-2mv) from 4 views...")
        mesh_px = generate_ai_mesh(traj, indices, idx_front, frames, masks_raw, valid, y_cut,
                                   cfg, out_dir)
        log("[4/5] STL...")
    else:
        dil = int(cfg["mask_dilation_px"])
        ker = np.ones((dil, dil), np.uint8) if dil > 1 else None
        masks = {i: (cv2.dilate(m.astype(np.uint8), ker).astype(bool) if ker is not None else m)
                 for i, m in masks_raw.items()}
        # maximum grid radius around the axis
        r_max = 0.0
        for i in indices:
            cols = np.nonzero(masks[i].any(axis=0))[0]
            r_max = max(r_max, abs(cols[0] - traj.axis_x[i]), abs(cols[-1] - traj.axis_x[i]))
        r_max = max(r_max * 1.05, 0.55 * traj.width)

        log("[3/5] Visual hull...")
        vs = float(cfg["voxel_px"])
        tol = float(cfg["tolerance"])
        # refinement on a coarse grid (fast), then the final hull at the requested resolution
        for it in range(int(cfg["refinement_iterations"])):
            g_c = visual_hull(traj, masks, valid, y_top, y_cut, r_max, max(vs, 4.0), max(tol, 0.12))
            iou = refine_views(g_c, traj, masks_raw, valid, y_cut)
            log(f"  refinement {it + 1}: mean IoU {iou:.3f}")
        grid = visual_hull(traj, masks, valid, y_top, y_cut, r_max, vs, tol)
        trim_bust(grid, traj.theta[idx_front],
                  neck_f + 0.3 * head_h - traj.dy[idx_front],
                  neck_f + 0.8 * head_h - traj.dy[idx_front])
        ious = []
        rows = np.arange(traj.height)[:, None]
        for i in indices:
            sil = hull_silhouette(grid, traj, i) & valid[i]
            ref = masks_raw[i] & valid[i] & (rows <= project_uv(traj, i, 0.0, y_cut, 0.0)[1])
            ious.append((sil & ref).sum() / max(1, (sil | ref).sum()))
        log(f"  silhouette consistency (mean IoU): {np.mean(ious):.3f}  (min {np.min(ious):.3f})")

        log("[4/5] Mesh and STL...")
        mesh_px = mesh_from_grid(grid, y_cut)
        if carve_face(grid, mesh_px, traj, idx_front, frames):
            mesh_px = mesh_from_grid(grid, y_cut)

    # scale to millimetres
    if cfg["height"]:
        mm_per_px = float(cfg["height"]) / np.ptp(mesh_px.vertices[:, 1])
        log(f"  scale from config: height {cfg['height']} mm")
    elif ipd_px:
        mm_per_px = float(cfg["ipd_mm"]) / ipd_px
        log(f"  real scale estimated from the interpupillary distance "
            f"({ipd_px:.1f} px = {cfg['ipd_mm']} mm)")
    else:
        mm_per_px = 250.0 / max(1, head_h)
        log("  scale estimated from an average head height (250 mm)")

    # STL orientation: front towards -Y, Z up, base at Z = 0
    V = rotate_view(mesh_px.vertices, traj.theta[idx_front])
    V_stl = np.stack([V[:, 0], V[:, 2], -V[:, 1]], axis=1) * mm_per_px
    V_stl[:, 0] -= V_stl[:, 0].mean()
    V_stl[:, 1] -= V_stl[:, 1].mean()
    V_stl[:, 2] -= V_stl[:, 2].min()
    mesh_stl = trimesh.Trimesh(vertices=V_stl, faces=mesh_px.faces.copy(), process=False)
    mesh_stl.fix_normals()
    stl_path = out_dir / f"{video.stem}.stl"
    mesh_stl.export(stl_path)
    ext = mesh_stl.extents
    log(f"  {stl_path.name}: {len(mesh_stl.faces)} triangles, "
        f"{ext[0]:.0f} x {ext[1]:.0f} x {ext[2]:.0f} mm, watertight={mesh_stl.is_watertight}")

    log("[5/5] Images...")
    cv2.imwrite(str(out_dir / "front_comparison.png"),
                comparison_image(mesh_px, traj, idx_front, frames[idx_front], y_top, y_cut))
    cv2.imwrite(str(out_dir / "panorama.png"),
                panorama_image(mesh_px, traj.theta[idx_front], int(cfg["panorama_views"]),
                               int(cfg["panorama_height"])))
    log(f"Done. Files in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
