"""
CPU-only sanity checks for the geometry in our_method/depth_init.py.
No GPU, MiDaS or dataset needed:  python -m pytest tests/ -q
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "our_method"))
from depth_init import qvec_to_rotmat, depth_to_world_points, align_scale_to_colmap  # noqa: E402


def _camera():
    K = np.array([[500.0, 0, 160], [0, 500.0, 120], [0, 0, 1]])
    q = np.array([np.cos(np.pi / 12), 0.0, np.sin(np.pi / 12), 0.0])  # 30 deg about y
    R = qvec_to_rotmat(q)
    t = np.array([0.2, -0.1, 1.5])
    return K, R, t


def test_rotation_is_orthonormal():
    _, R, _ = _camera()
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-4)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-4)


def test_backprojection_roundtrip():
    """Back-project a depth map to world points, re-project them: pixels must match."""
    K, R, t = _camera()
    H, W, stride = 240, 320, 8
    depth = np.full((H, W), 4.0) + np.linspace(0, 2, W)[None, :]
    pts_w = depth_to_world_points(depth, K, R, t, stride=stride)
    pts_c = (R @ pts_w.T).T + t
    uv = (K @ pts_c.T).T
    uv = uv[:, :2] / uv[:, 2:3]
    u, v = np.meshgrid(np.arange(0, W, stride), np.arange(0, H, stride))
    assert np.allclose(uv[:, 0], u.ravel(), atol=1e-4)
    assert np.allclose(uv[:, 1], v.ravel(), atol=1e-4)
    assert np.allclose(pts_c[:, 2], depth[v, u].ravel(), atol=1e-4)


def test_scale_alignment_recovers_scale_and_shift():
    """MiDaS depth is only correct up to scale+shift; least squares on SfM anchors fixes it."""
    K, R, t = _camera()
    H, W = 240, 320
    rng = np.random.default_rng(0)
    true_s, true_b = 12.5, 0.8
    metric = 3.0 + 4.0 * rng.random((H, W))
    mono = (metric - true_b) / true_s                    # what a relative-depth net "sees"

    # build fake COLMAP anchors from the metric depth
    n = 500
    xs, ys = rng.integers(0, W, n), rng.integers(0, H, n)
    d = metric[ys, xs]
    pts_c = np.stack([(xs - K[0, 2]) * d / K[0, 0], (ys - K[1, 2]) * d / K[1, 1], d], 1)
    pts_w = (R.T @ (pts_c.T - t.reshape(3, 1))).T
    points3d = {i: pts_w[i] for i in range(n)}
    img = {"xys": np.stack([xs, ys], 1).astype(float), "point3D_ids": np.arange(n)}

    s, b = align_scale_to_colmap(mono, img, points3d, K, R, t)
    assert abs(s - true_s) < 1e-3 and abs(b - true_b) < 1e-3
