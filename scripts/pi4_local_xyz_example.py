#!/usr/bin/env python3
"""Runnable example: π⁴ local XYZ -> COLMAP4D ray_grid + depth_map (12 B/px vs 16 B/px).

Demonstrates:
1. Converting per-frame π⁴ camera-local XYZ (varying rays under one CAMERA_ID) to
   `z_normalized` + `z_depth` (default, 12 B/px dense float payload at float32) AND
   `unit_xyz` + `ray_distance` (16 B/px dense float payload at float32).
2. Measuring exact on-disk file sizes (with no compression claim) and round-trip XYZ errors.
3. Motion/track sub-pixel lifting via integer-4-neighbor XYZ reconstruction followed by
   bilinear interpolation (preserving original lift semantics vs naive separate interpolation).
4. OpenCV integer-center -> COLMAP half-pixel (+0.5) conversion, invalid masks, optional
   confidence, non-central per-pixel origins, and SE(3) pose + scale equivariance.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from colmap4d.colmap_io import (
    BaseModel,
    Camera,
    Image,
    Point3D,
    write_cameras_bin,
    write_images_bin,
    write_points3D_bin,
)
from colmap4d.convert.pi4_local_xyz import Pi4LocalXyzFrame, convert_pi4_sequence_local_xyz
from colmap4d.ray_depth import (
    PixelDomain,
    lift_depth_to_local_xyz,
    lift_pixels_local_xyz,
    lift_pixels_world_xyz,
    opencv_to_colmap_xy,
    read_image_ray_depth,
    validate_ray_depth,
)


def _reference_bilinear_xyz(local_xyz: np.ndarray, valid: np.ndarray, uv: np.ndarray):
    """Ground-truth bilinear interpolation directly on the original local_xyz grid."""
    h, w = local_xyz.shape[:2]
    out = np.zeros((len(uv), 3), dtype=np.float64)
    ok = np.zeros(len(uv), dtype=bool)
    for i, (x, y) in enumerate(uv):
        if not (0.0 <= x <= w - 1 and 0.0 <= y <= h - 1):
            continue
        u0 = int(np.floor(x))
        v0 = int(np.floor(y))
        a = x - u0
        b = y - v0
        u1 = u0 + 1 if a > 0.0 else u0
        v1 = v0 + 1 if b > 0.0 else v0
        if not (valid[v0, u0] and valid[v0, u1] and valid[v1, u0] and valid[v1, u1]):
            continue
        out[i] = (
            (1 - a) * (1 - b) * local_xyz[v0, u0]
            + a * (1 - b) * local_xyz[v0, u1]
            + (1 - a) * b * local_xyz[v1, u0]
            + a * b * local_xyz[v1, u1]
        )
        ok[i] = True
    return out, ok


def _naive_separate_bilinear_xyz(ray_grid, depth_map, uv: np.ndarray):
    """Anti-pattern: bilinearly interpolate rays and depth separately, then combine."""
    h, w = depth_map.values.shape
    out = np.zeros((len(uv), 3), dtype=np.float64)
    for i, (x, y) in enumerate(uv):
        u0 = int(np.floor(x))
        v0 = int(np.floor(y))
        a = x - u0
        b = y - v0
        u1 = min(u0 + 1, w - 1)
        v1 = min(v0 + 1, h - 1)
        w00, w01, w10, w11 = (1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b
        r_interp = (
            w00 * ray_grid.rays[v0, u0]
            + w01 * ray_grid.rays[v0, u1]
            + w10 * ray_grid.rays[v1, u0]
            + w11 * ray_grid.rays[v1, u1]
        )
        d_interp = float(
            w00 * depth_map.values[v0, u0]
            + w01 * depth_map.values[v0, u1]
            + w10 * depth_map.values[v1, u0]
            + w11 * depth_map.values[v1, u1]
        )
        if ray_grid.meta.ray_encoding == "z_normalized":
            out[i] = np.array([d_interp * r_interp[0], d_interp * r_interp[1], d_interp])
        else:
            d_unit = r_interp / np.linalg.norm(r_interp)
            out[i] = d_interp * d_unit
    return out


def _make_synthetic_pi4_scene(height: int = 48, width: int = 64):
    """Build a 3-frame synthetic π⁴-style capture (shared CAMERA_ID=1, varying per-frame rays)."""
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    cameras = {1: Camera(1, "PINHOLE", width, height, [42.0, 42.0, width / 2.0, height / 2.0])}
    # Non-identity unit quaternions and translations in meters.
    q1 = np.array([1.0, 0.0, 0.0, 0.0])
    q2 = np.array([0.9659258262890683, 0.0, 0.25881904510252074, 0.0])  # 30 deg yaw
    q3 = np.array([0.9238795325112867, 0.22094238269039454, 0.3124597101909134, 0.0])
    q3 = q3 / np.linalg.norm(q3)
    images = {
        1: Image(1, "frame_0001.png", 1, q1.tolist(), [0.0, 0.0, 0.0], [], []),
        2: Image(2, "frame_0002.png", 1, q2.tolist(), [0.4, -0.1, 0.2], [], []),
        3: Image(3, "frame_0003.png", 1, q3.tolist(), [-0.3, 0.25, 0.5], [], []),
    }
    points = {1: Point3D(1, [0.0, 0.0, 2.0], [128, 128, 128], 0.0, [])}
    base = BaseModel(cameras=cameras, images=images, points3D=points)

    domain = PixelDomain.identity(width, height, pixel_convention="integer_center")
    frames: list[Pi4LocalXyzFrame] = []
    gt_xyz: dict[int, np.ndarray] = {}
    gt_valid: dict[int, np.ndarray] = {}

    # Wide-FOV varying focal/distortion per frame (simulating Pi4 per-frame ray regression).
    for idx, (fx, fy, k1, shift_x) in enumerate(
        [(36.0, 36.0, 0.12, 0.0), (39.5, 38.0, -0.08, 1.3), (33.0, 35.0, 0.18, -0.9)], start=1
    ):
        cx = (width - 1) / 2.0 + shift_x
        cy = (height - 1) / 2.0
        xn = (u - cx) / fx
        yn = (v - cy) / fy
        r2 = xn * xn + yn * yn
        # Strong off-axis rays with radial warp (per-frame unique).
        rx = xn * (1.0 + k1 * r2)
        ry = yn * (1.0 + k1 * r2)
        # Depth step + smooth slope to stress-test bilinear lifting across depth gradients.
        z = 1.5 + 0.08 * u + 0.05 * v + np.where(u >= width // 2, 2.4, 0.0)
        xyz = np.stack([rx * z, ry * z, z], axis=-1)

        # Inject invalid pixels (behind-camera Z<=0, NaN, zero vector).
        valid = np.ones((height, width), dtype=bool)
        xyz[0, 0] = [0.0, 0.0, 0.0]
        xyz[5, 5] = [1.0, 0.2, -0.5]
        xyz[6, 6] = [np.nan, 0.0, 2.0]
        valid[0, 0] = False
        valid[5, 5] = False
        valid[6, 6] = False
        conf = np.clip(1.0 / (1.0 + 0.1 * r2), 0.1, 1.0)
        conf[~valid] = 0.0

        frames.append(
            Pi4LocalXyzFrame(
                image_id=idx,
                camera_id=1,
                local_xyz=xyz,
                pixel_domain=domain,
                valid_mask=None,  # let converter detect invalid pixels automatically
                confidence=conf,
            )
        )
        gt_xyz[idx] = xyz
        gt_valid[idx] = valid

    return base, frames, gt_xyz, gt_valid


def run_demo(out_root: Path | None = None) -> dict[str, dict[str, float]]:
    """Run both encodings and return measured byte counts and numerical errors."""
    results: dict[str, dict[str, float]] = {}
    tmp_ctx = tempfile.TemporaryDirectory() if out_root is None else None
    try:
        root = Path(tmp_ctx.name) if tmp_ctx is not None else Path(out_root)
        base, frames, gt_xyz, gt_valid = _make_synthetic_pi4_scene()
        h, w = frames[0].local_xyz.shape[:2]
        pixels = h * w

        # Sub-pixel queries including off-axis corners, depth-jump boundary, and edges.
        queries_opencv = np.array(
            [
                [1.35, 1.75],
                [w - 2.25, h - 2.65],  # strongly off-axis corner
                [w / 2.0 - 0.5, h / 2.0 + 0.25],  # straddling depth jump
                [0.0, h - 1.0],  # exact boundary corner
                [w - 1.0, 0.0],  # exact boundary corner
                [w - 1.0, h - 1.0],  # exact bottom-right corner
            ],
            dtype=np.float64,
        )
        queries_colmap = np.stack(
            opencv_to_colmap_xy(queries_opencv[:, 0], queries_opencv[:, 1]), axis=-1
        )
        ref_xyz, ref_ok = _reference_bilinear_xyz(gt_xyz[2], gt_valid[2], queries_opencv)

        for label, enc, kind in (
            ("z_normalized+z_depth", "z_normalized", "z_depth"),
            ("unit_xyz+ray_distance", "unit_xyz", "ray_distance"),
        ):
            model_dir = root / label.replace("+", "_")
            model_dir.mkdir(parents=True, exist_ok=True)
            write_cameras_bin(model_dir / "cameras.bin", base.cameras)
            write_images_bin(model_dir / "images.bin", base.images)
            write_points3D_bin(model_dir / "points3D.bin", base.points3D)

            convert_pi4_sequence_local_xyz(
                model_dir,
                frames,
                ray_encoding=enc,
                depth_kind=kind,
                dtype="float32",
                length_unit="meter",
                base_model=base,
            )
            problems = validate_ray_depth(model_dir, base_model=base, check_arrays=True)
            assert problems == [], f"unexpected validation problems: {problems}"

            # Per-image random access read (frame 2 only).
            rg, dm = read_image_ray_depth(model_dir, 2, base_model=base)
            lifted_dense, lifted_ok = lift_depth_to_local_xyz(dm, rg)
            assert np.array_equal(lifted_ok, gt_valid[2])
            dense_err = np.linalg.norm(lifted_dense[lifted_ok] - gt_xyz[2][lifted_ok], axis=-1)

            # Sub-pixel lift via OpenCV integer-center AND via COLMAP half-pixel (+0.5).
            q_xyz_cv, q_ok_cv = lift_pixels_local_xyz(
                dm, rg, queries_opencv, coord_space="integer_center"
            )
            q_xyz_cm, q_ok_cm = lift_pixels_local_xyz(
                dm, rg, queries_colmap, coord_space="colmap_half_pixel"
            )
            assert np.array_equal(q_ok_cv, ref_ok)
            assert np.array_equal(q_ok_cm, ref_ok)
            np.testing.assert_allclose(q_xyz_cv, q_xyz_cm, atol=1e-12)

            # World lift sanity check.
            w_xyz, w_ok = lift_pixels_world_xyz(
                dm, rg, base.images[2], queries_opencv, coord_space="integer_center"
            )
            assert np.array_equal(w_ok, ref_ok)
            assert np.all(np.isfinite(w_xyz))

            subpix_err = np.linalg.norm(q_xyz_cv[ref_ok] - ref_xyz[ref_ok], axis=-1)
            naive_xyz = _naive_separate_bilinear_xyz(rg, dm, queries_opencv[:3])
            naive_err = np.linalg.norm(naive_xyz - ref_xyz[:3], axis=-1)

            ray_bytes = (model_dir / rg.meta.path).stat().st_size
            dep_bytes = (model_dir / dm.meta.path).stat().st_size
            raw_xyz_bytes = pixels * 3 * 4  # float32 XYZ baseline (12 B/px)
            dense_float_bpx = (rg.rays.nbytes + dm.values.nbytes) / pixels
            total_bpx_with_mask_conf = (ray_bytes + dep_bytes) / pixels

            results[label] = {
                "pixels": float(pixels),
                "raw_xyz_f32_bytes": float(raw_xyz_bytes),
                "ray_file_bytes": float(ray_bytes),
                "depth_file_bytes": float(dep_bytes),
                "dense_float_bytes_per_px": dense_float_bpx,
                "total_disk_bytes_per_px_with_mask_conf_headers": total_bpx_with_mask_conf,
                "dense_max_abs_err_m": float(np.max(dense_err)),
                "dense_rms_err_m": float(np.sqrt(np.mean(dense_err * dense_err))),
                "subpix_max_abs_err_m": float(np.max(subpix_err)),
                "naive_separate_interp_max_err_m": float(np.max(naive_err)),
            }
        return results
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main() -> None:
    stats = run_demo()
    for label, row in stats.items():
        print(f"=== {label} ===")
        for key, val in row.items():
            if "err" in key:
                print(f"  {key}: {val:.3e}")
            else:
                print(f"  {key}: {val:.2f}")


if __name__ == "__main__":
    main()
