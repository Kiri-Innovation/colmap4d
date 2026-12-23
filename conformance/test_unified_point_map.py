"""Conformance tests for the unified experimental point_map format (.c4pm + point_maps.json v2)."""

from __future__ import annotations

import builtins
import json
import math
import struct
import warnings
from pathlib import Path

import pytest

import colmap4d
from colmap4d import colmap_io, model, point_map, ray_depth, sidecar, validate
from colmap4d.colmap_io import BaseModel, Camera, Image
from colmap4d.convert.pi4_local_xyz import (
    Pi4LocalXyzFrame,
    convert_pi4_sequence_to_point_map,
)
from colmap4d.point_map import (
    POINT_MAP_BINARY_VERSION,
    POINT_MAP_EXT_NAME,
    POINT_MAP_MAGIC,
    POINT_MAP_MANIFEST_VERSION,
    PointMapMeta,
    camera_to_ray_grid,
    group_point_map_times_by_clock_domain,
    lift_point_map_pixels_world_xyz,
    lift_point_map_to_local_xyz,
    lift_point_map_to_world_xyz,
    load_point_maps_manifest,
    normalize_point_map_fields,
    point_maps_t0_ns,
    read_point_map,
    read_point_map_file,
    read_point_map_header,
    read_point_map_with_ray_grid,
    rebase_point_map_time_seconds_f32,
    resolve_point_map_time,
    resolve_point_maps_times,
    sample_point_map_pixels,
    unproject_camera_pixels,
    validate_point_maps,
    write_point_map_file,
    write_unified_point_map,
)
from colmap4d.ray_depth import (
    PixelDomain,
    RayGridBinding,
    detect_legacy_point_maps,
    read_legacy_point_map,
    write_depth_map,
    write_ray_grid,
)

np = pytest.importorskip("numpy")


def _make_base_model(
    model_dir: Path,
    *,
    width: int = 8,
    height: int = 6,
    cameras: dict[int, Camera] | None = None,
    images: dict[int, Image] | None = None,
) -> BaseModel:
    model_dir.mkdir(parents=True, exist_ok=True)
    if cameras is None:
        cameras = {
            1: Camera(
                id=1,
                model="PINHOLE",
                width=width,
                height=height,
                params=[10.0, 10.0, width / 2.0, height / 2.0],
            )
        }
    if images is None:
        images = {
            1: Image(
                id=1,
                name="frame_0001.png",
                camera_id=1,
                qvec=[1.0, 0.0, 0.0, 0.0],
                tvec=[0.0, 0.0, 0.0],
                xys=[],
                point3D_ids=[],
            )
        }
    colmap_io.write_cameras_bin(model_dir / "cameras.bin", cameras)
    colmap_io.write_images_bin(model_dir / "images.bin", images)
    colmap_io.write_points3D_bin(model_dir / "points3D.bin", {})
    return BaseModel(cameras=cameras, images=images, points3D={})


def _pinhole_xyz(camera: Camera, depth: np.ndarray, domain: PixelDomain) -> np.ndarray:
    h, w = domain.height, domain.width
    rows, cols = np.indices((h, w), dtype=np.float64)
    xc, yc = domain.grid_index_to_source_colmap(cols, rows)
    fx, fy, cx, cy = camera.params
    rx = (xc - cx) / fx
    ry = (yc - cy) / fy
    return np.stack([rx * depth, ry * depth, depth], axis=-1)


# --------------------------------------------------------------------------- #
# 1. Field grammar & canonical order
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("XYZ", ("X", "Y", "Z")),
        (("X", "Y", "Z"), ("X", "Y", "Z")),
        ("XYZRGB", ("X", "Y", "Z", "R", "G", "B")),
        ("D", ("D",)),
        (("D",), ("D",)),
        ("RGBD", ("R", "G", "B", "D")),
        ("XYZD", ("X", "Y", "Z", "D")),
        ("XYZRGBD", ("X", "Y", "Z", "R", "G", "B", "D")),
    ],
)
def test_normalize_point_map_fields_valid(raw, expected):
    assert normalize_point_map_fields(raw) == expected


@pytest.mark.parametrize(
    "bad",
    [
        "",
        (),
        ("X", "Y"),
        ("X", "Z"),
        ("Z",),
        ("R", "G", "B"),
        ("R", "D"),
        ("D", "R", "G", "B"),
        ("R", "G", "B", "X", "Y", "Z"),
        ("X", "X", "Y", "Z"),
        ("X", "Y", "Z", "A"),
    ],
)
def test_normalize_point_map_fields_rejects_invalid(bad):
    with pytest.raises(ValueError):
        normalize_point_map_fields(bad)


# --------------------------------------------------------------------------- #
# 2. All field combinations roundtrip, color dtypes/ranges, alignment & mmap
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("fields", ["XYZ", "XYZRGB", "D", "RGBD", "XYZD", "XYZRGBD"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("color_dtype", ["uint8", "float32"])
@pytest.mark.parametrize("mmap_mode", [None, "r"])
def test_all_field_combinations_roundtrip(tmp_path, fields, dtype, color_dtype, mmap_mode):
    h, w = 5, 7
    dom = PixelDomain.identity(w, h, pixel_convention="integer_center")
    rng = np.random.default_rng(123)
    np_dt = np.float32 if dtype == "float32" else np.float64

    depth = rng.uniform(1.0, 10.0, size=(h, w)).astype(np_dt)
    xyz = np.stack(
        [
            rng.uniform(-2.0, 2.0, size=(h, w)).astype(np_dt),
            rng.uniform(-2.0, 2.0, size=(h, w)).astype(np_dt),
            depth.copy(),
        ],
        axis=-1,
    )
    rgb = (
        rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        if color_dtype == "uint8"
        else rng.uniform(0.0, 1.0, size=(h, w, 3)).astype(np.float32)
    )
    mask = np.ones((h, w), dtype=bool)
    mask[0, 0] = False
    conf = rng.uniform(0.0, 1.0, size=(h, w)).astype(np_dt)

    has_xyz = "X" in fields
    has_rgb = "R" in fields
    has_d = "D" in fields
    sub_dir = tmp_path / f"{fields}_{dtype}_{color_dtype}_{mmap_mode}"

    meta = write_unified_point_map(
        sub_dir,
        image_id=7,
        camera_id=1,
        pixel_domain=dom,
        fields=fields,
        xyz=xyz if has_xyz else None,
        rgb=rgb if has_rgb else None,
        depth=depth if has_d else None,
        valid_mask=mask,
        confidence=conf,
        dtype=dtype,
        color_dtype=color_dtype if has_rgb else None,
        color_space="linear" if has_rgb else None,
        depth_kind="z_depth" if has_d else None,
        meters_per_unit=1.0,
        provenance="synthetic_test",
    )
    assert meta.fields == normalize_point_map_fields(fields)
    assert not (sub_dir / "depth_maps.json").exists()

    # Check binary header alignment (zero-dep)
    c4pm_path = sub_dir / meta.path
    hdr = read_point_map_header(c4pm_path)
    assert hdr.version == POINT_MAP_BINARY_VERSION
    assert hdr.fields == meta.fields
    assert hdr.data_offset % 8 == 0
    for off in (
        hdr.xyz_offset,
        hdr.depth_offset,
        hdr.confidence_offset,
        hdr.rgb_offset,
        hdr.valid_mask_offset,
    ):
        if off is not None:
            assert off % 8 == 0
    assert c4pm_path.stat().st_size == hdr.expected_file_size

    # Read back and verify exact bit-level fidelity
    with read_point_map(sub_dir, 7, mmap_mode=mmap_mode) as pm:
        assert pm.meta == meta
        if has_xyz:
            assert np.array_equal(pm.xyz, xyz)
        else:
            assert pm.xyz is None
        if has_d:
            assert np.array_equal(pm.depth, depth)
            assert pm.meta.depth_kind == "z_depth"
        else:
            assert pm.depth is None
        if has_rgb:
            assert np.array_equal(pm.rgb, rgb)
            assert pm.meta.color_dtype == color_dtype
            assert pm.meta.color_space == "linear"
            rgb_f = pm.rgb_float32()
            rgb_u = pm.rgb_uint8()
            assert rgb_f.dtype == np.float32 and rgb_u.dtype == np.uint8
            assert float(rgb_f.min()) >= 0.0 and float(rgb_f.max()) <= 1.0
        else:
            assert pm.rgb is None
        assert np.array_equal(pm.valid_mask, mask)
        assert np.array_equal(pm.confidence, conf)
        assert np.array_equal(pm.effective_valid_mask(), mask)
        arr = pm.as_array(dtype=dtype)
        assert arr.shape == (h, w, len(meta.fields))

    assert validate_point_maps(sub_dir, check_arrays=True) == []


def test_interleaved_data_write_and_top_level_lazy_exports(tmp_path):
    h, w = 4, 5
    dom = PixelDomain.identity(w, h)
    rgb_f = np.linspace(0.0, 1.0, h * w * 3, dtype=np.float32).reshape(h, w, 3)
    dep = np.full((h, w, 1), 3.5, dtype=np.float32)
    interleaved = np.concatenate([rgb_f, dep], axis=-1)

    meta = colmap4d.write_unified_point_map(
        tmp_path,
        image_id=1,
        camera_id=1,
        pixel_domain=dom,
        fields="RGBD",
        data=interleaved,
        meters_per_unit=1.0,
    )
    assert meta.color_dtype == "float32"
    with colmap4d.read_point_map(tmp_path, 1) as pm:
        assert np.allclose(pm.as_array(), interleaved, atol=0.0)


# --------------------------------------------------------------------------- #
# 3. Invalid values, depth_kind rejection, color range & binary corruption
# --------------------------------------------------------------------------- #
def test_invalid_values_depth_kind_and_color_range_rejected(tmp_path):
    h, w = 4, 4
    dom = PixelDomain.identity(w, h)
    dep = np.full((h, w), 2.0, dtype=np.float32)
    xyz = np.ones((h, w, 3), dtype=np.float32)

    # ray_distance is explicitly rejected in unified point_map
    with pytest.raises(ValueError, match="z_depth"):
        write_unified_point_map(
            tmp_path, image_id=1, pixel_domain=dom, depth=dep, depth_kind="ray_distance"
        )

    # Partial-NaN in XYZ without valid_mask rejected
    xyz_pnan = xyz.copy()
    xyz_pnan[1, 1, 0] = np.nan
    with pytest.raises(ValueError, match="partial-NaN"):
        write_unified_point_map(tmp_path, image_id=1, pixel_domain=dom, xyz=xyz_pnan)

    # All-NaN in XYZ without valid_mask is accepted and reflected in effective_valid_mask()
    xyz_nan = xyz.copy()
    xyz_nan[1, 1, :] = np.nan
    write_unified_point_map(tmp_path, image_id=1, pixel_domain=dom, xyz=xyz_nan)
    with read_point_map(tmp_path, 1) as pm:
        eff = pm.effective_valid_mask()
        assert not eff[1, 1]
        assert int(eff.sum()) == h * w - 1

    # +/-Inf rejected
    dep_inf = dep.copy()
    dep_inf[0, 0] = np.inf
    with pytest.raises(ValueError, match="inf"):
        write_unified_point_map(tmp_path, image_id=2, pixel_domain=dom, depth=dep_inf)

    # Out-of-range float32 RGB rejected
    rgb_bad = np.full((h, w, 3), 1.2, dtype=np.float32)
    with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
        write_unified_point_map(tmp_path, image_id=2, pixel_domain=dom, depth=dep, rgb=rgb_bad)

    rgb_neg = np.full((h, w, 3), -0.01, dtype=np.float32)
    with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
        write_unified_point_map(tmp_path, image_id=2, pixel_domain=dom, depth=dep, rgb=rgb_neg)

    # Non-0/1 valid_mask rejected
    bad_mask = np.full((h, w), 2, dtype=np.uint8)
    with pytest.raises(ValueError, match="0/1"):
        write_unified_point_map(
            tmp_path, image_id=2, pixel_domain=dom, depth=dep, valid_mask=bad_mask
        )


def test_binary_c4pm_corruption_and_path_guards(tmp_path):
    h, w = 3, 5
    xyz = np.ones((h, w, 3), dtype=np.float32)
    rgb = np.full((h, w, 3), 128, dtype=np.uint8)
    mask = np.ones((h, w), dtype=bool)
    p = tmp_path / "sample.c4pm"
    write_point_map_file(p, image_id=1, xyz=xyz, rgb=rgb, valid_mask=mask)
    good = p.read_bytes()

    # Bad magic
    bad_magic = tmp_path / "bad_magic.c4pm"
    bad_magic.write_bytes(b"NOPE0000" + good[8:])
    with pytest.raises(ValueError, match="magic"):
        read_point_map_header(bad_magic)

    # Truncated
    trunc = tmp_path / "trunc.c4pm"
    trunc.write_bytes(good[:-1])
    with pytest.raises(ValueError, match="file size mismatch"):
        read_point_map_header(trunc)

    # Trailing garbage
    trail = tmp_path / "trail.c4pm"
    trail.write_bytes(good + b"\x00")
    with pytest.raises(ValueError, match="file size mismatch"):
        read_point_map_header(trail)

    # Non-zero alignment padding between rgb (3*5*3 = 45 bytes, padded by 3 bytes) and valid_mask
    hdr = read_point_map_header(p)
    assert hdr.rgb_offset is not None and hdr.valid_mask_offset is not None
    pad_off = hdr.rgb_offset + h * w * 3
    assert hdr.valid_mask_offset > pad_off
    bad_pad_bytes = bytearray(good)
    bad_pad_bytes[pad_off] = 0xFF
    bad_pad = tmp_path / "bad_pad.c4pm"
    bad_pad.write_bytes(bytes(bad_pad_bytes))
    with pytest.raises(ValueError, match="padding"):
        read_point_map_header(bad_pad)

    # Bad mask byte value (2)
    bad_m_bytes = bytearray(good)
    bad_m_bytes[hdr.valid_mask_offset] = 2
    bad_m = tmp_path / "bad_mask.c4pm"
    bad_m.write_bytes(bytes(bad_m_bytes))
    with pytest.raises(ValueError, match="0 or 1"):
        read_point_map_file(bad_m)

    # Non-zero reserved field
    bad_res = bytearray(good)
    struct.pack_into("<I", bad_res, 36, 1)
    bad_res_p = tmp_path / "bad_res.c4pm"
    bad_res_p.write_bytes(bytes(bad_res))
    with pytest.raises(ValueError, match="reserved"):
        read_point_map_header(bad_res_p)

    # Path traversal rejected
    dom = PixelDomain.identity(w, h)
    with pytest.raises(ValueError, match="unsafe relative path"):
        write_unified_point_map(
            tmp_path, image_id=1, pixel_domain=dom, xyz=xyz, relpath="../escape.c4pm"
        )


def test_zero_dep_unified_point_map_without_numpy(tmp_path, monkeypatch):
    h, w = 4, 6
    base = _make_base_model(tmp_path, width=w, height=h)
    dom = PixelDomain.identity(w, h)
    write_unified_point_map(
        tmp_path,
        image_id=1,
        camera_id=1,
        pixel_domain=dom,
        depth=np.full((h, w), 3.0, dtype=np.float32),
        meters_per_unit=1.0,
    )

    real_import = builtins.__import__

    def _block_numpy(name, *args, **kwargs):
        if name == "numpy" or name.startswith("numpy."):
            raise ImportError("blocked numpy for zero-dep test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_numpy)
    manifest = load_point_maps_manifest(tmp_path)
    assert manifest.source_format == "unified_v2"
    assert 1 in manifest.point_maps
    hdr = read_point_map_header(tmp_path / manifest.point_maps[1].path)
    assert hdr.fields == ("D",) and hdr.depth_kind == "z_depth"
    assert validate_point_maps(tmp_path, base_model=base, check_arrays=False) == []
    assert model.validate_full(tmp_path) == []


# --------------------------------------------------------------------------- #
# 4. Standard COLMAP camera unprojection (PINHOLE, RADIAL, OPENCV, FISHEYE)
#    + pixel center alignment + pycolmap cross-check
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("model_name", "params"),
    [
        ("SIMPLE_PINHOLE", [500.0, 160.0, 120.0]),
        ("PINHOLE", [520.0, 510.0, 162.5, 118.25]),
        ("SIMPLE_RADIAL", [500.0, 160.0, 120.0, -0.08]),
        ("RADIAL", [500.0, 160.0, 120.0, -0.08, 0.015]),
        ("OPENCV", [520.0, 515.0, 160.0, 120.0, -0.09, 0.02, 0.001, -0.002]),
        ("OPENCV_FISHEYE", [300.0, 300.0, 160.0, 120.0, -0.02, 0.005, -0.001, 0.0002]),
    ],
)
def test_standard_camera_unprojection_matches_pycolmap_and_lifts_depth(
    tmp_path, model_name, params
):
    w, h = 320, 240
    cam = Camera(id=1, model=model_name, width=w, height=h, params=params)
    # Test grid of COLMAP half-pixel coordinates
    xs = np.linspace(20.5, w - 20.5, 9)
    ys = np.linspace(20.5, h - 20.5, 7)
    gx, gy = np.meshgrid(xs, ys)
    unit_rays, ok = unproject_camera_pixels(cam, gx, gy)
    assert np.all(ok)
    norms = np.linalg.norm(unit_rays, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-12)

    # Cross-verify against pycolmap if installed
    pycolmap = pytest.importorskip("pycolmap")
    pycam = pycolmap.Camera(model=model_name, width=w, height=h, params=params)
    for x, y, ray in zip(gx.ravel(), gy.ravel(), unit_rays.reshape(-1, 3)):
        # pycolmap.cam_from_img returns normalized (x/z, y/z) for pinhole/radial/opencv
        # or cam_from_img on fisheye returns (rx, ry) = (dx/dz, dy/dz)
        c2 = pycam.cam_from_img(np.array([x, y], dtype=np.float64))
        expected_dir = np.array([c2[0], c2[1], 1.0], dtype=np.float64)
        expected_dir /= np.linalg.norm(expected_dir)
        assert np.allclose(ray, expected_dir, atol=1e-8)

    # Test RGBD point_map lifting with standard camera (NO ray_grid!)
    dom = PixelDomain.resized(16, 12, w, h, pixel_convention="integer_center", align_corners=False)
    depth = np.linspace(1.5, 6.0, 12 * 16, dtype=np.float32).reshape(12, 16)
    rgb = np.full((12, 16, 3), 200, dtype=np.uint8)
    write_unified_point_map(
        tmp_path,
        image_id=1,
        camera_id=1,
        pixel_domain=dom,
        rgb=rgb,
        depth=depth,
        meters_per_unit=1.0,
    )
    assert not (tmp_path / "ray_grids.json").exists()
    with read_point_map(tmp_path, 1) as pm:
        xyz, valid = lift_point_map_to_local_xyz(pm, camera=cam)
        assert np.all(valid)
        assert np.allclose(xyz[..., 2], depth.astype(np.float64), atol=1e-6)
        # Reproject every lifted 3D point back through pycolmap and verify sub-1e-5 px accuracy!
        rows, cols = np.indices((12, 16), dtype=np.float64)
        x_src, y_src = dom.grid_index_to_source_colmap(cols, rows)
        for v_i in (0, 5, 11):
            for u_i in (0, 7, 15):
                pt = xyz[v_i, u_i]
                img_pt = pycam.img_from_cam(pt / pt[2])
                assert np.allclose(img_pt, [x_src[v_i, u_i], y_src[v_i, u_i]], atol=1e-5)


def test_pixel_center_convention_and_subpixel_lifting(tmp_path):
    w, h = 10, 8
    cam = Camera(id=1, model="PINHOLE", width=w, height=h, params=[100.0, 100.0, 5.0, 4.0])
    dom = PixelDomain.cropped_and_resized(
        4,
        4,
        w,
        h,
        crop_x=2.0,
        crop_y=1.0,
        crop_w=4.0,
        crop_h=4.0,
        pixel_convention="integer_center",
    )
    depth = np.full((4, 4), 2.0, dtype=np.float64)
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    rgb[1, 2] = [100, 150, 200]
    write_unified_point_map(
        tmp_path, image_id=1, camera_id=1, pixel_domain=dom, rgb=rgb, depth=depth, dtype="float64"
    )
    with read_point_map(tmp_path, 1) as pm:
        dense_xyz, dense_ok = lift_point_map_to_local_xyz(pm, camera=cam)
        assert np.all(dense_ok)
        # Grid pixel (u=2, v=1) has source COLMAP center (2 + 2.5, 1 + 1.5) = (4.5, 2.5)
        expected = np.array([(4.5 - 5.0) / 100.0 * 2.0, (2.5 - 4.0) / 100.0 * 2.0, 2.0])
        assert np.allclose(dense_xyz[1, 2], expected, atol=1e-12)

        # Query same physical point in all 4 coord spaces
        p_int, ok1, c1 = sample_point_map_pixels(
            pm, [2.0, 1.0], camera=cam, coord_space="integer_center"
        )
        p_col, ok2, c2 = sample_point_map_pixels(
            pm, [2.5, 1.5], camera=cam, coord_space="colmap_half_pixel"
        )
        p_src_c, ok3, _ = sample_point_map_pixels(
            pm, [4.5, 2.5], camera=cam, coord_space="source_colmap"
        )
        p_src_i, ok4, _ = sample_point_map_pixels(
            pm, [4.0, 2.0], camera=cam, coord_space="source_integer_center"
        )
        assert ok1 and ok2 and ok3 and ok4
        for p in (p_int, p_col, p_src_c, p_src_i):
            assert np.allclose(p, expected, atol=1e-12)
        assert np.allclose(c1, np.array([100, 150, 200]) / 255.0, atol=1e-6)
        assert np.allclose(c2, c1, atol=1e-6)

        # camera_to_ray_grid produces identical XYZ
        rg = camera_to_ray_grid(cam, dom, dtype="float64")
        assert np.allclose(rg.rays[..., 0] * 2.0, dense_xyz[..., 0], atol=1e-12)


# --------------------------------------------------------------------------- #
# 5. Decoupling: per-image ray_grid, non-central origins, NO implicit domain
# --------------------------------------------------------------------------- #
def test_noncentral_ray_grid_intersection_and_per_image_ownership(tmp_path):
    h, w = 4, 5
    base = _make_base_model(
        tmp_path,
        width=w,
        height=h,
        images={
            1: Image(1, "f1.png", 1, [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [], []),
            2: Image(2, "f2.png", 1, [0.0, 1.0, 0.0, 0.0], [1.0, -2.0, 3.0], [], []),
        },
    )
    dom = PixelDomain.identity(w, h, pixel_convention="integer_center")
    rng = np.random.default_rng(42)

    # Frame 1: z_normalized + non-central per-pixel origins
    origins1 = rng.uniform(-0.2, 0.2, size=(h, w, 3)).astype(np.float64)
    rays1 = rng.uniform(-0.4, 0.4, size=(h, w, 2)).astype(np.float64)
    depth1 = rng.uniform(1.0, 4.0, size=(h, w)).astype(np.float64)
    # Make one pixel have depth <= oz (behind origin -> must be invalid!)
    depth1[0, 0] = origins1[0, 0, 2] - 0.1
    write_ray_grid(
        tmp_path,
        ray_grid_id="rg_img1",
        binding=RayGridBinding(scope="image", camera_id=1, image_id=1),
        pixel_domain=dom,
        rays=rays1,
        ray_encoding="z_normalized",
        origins=origins1,
        dtype="float64",
    )
    write_unified_point_map(
        tmp_path,
        image_id=1,
        camera_id=1,
        ray_grid_id="rg_img1",
        pixel_domain=dom,
        depth=depth1,
        dtype="float64",
    )

    # Frame 2: unit_xyz + non-central per-pixel origins (different ray_grid per image!)
    origins2 = rng.uniform(-0.3, 0.3, size=(h, w, 3)).astype(np.float64)
    raw_dirs = np.concatenate(
        [rng.uniform(-0.5, 0.5, size=(h, w, 2)), np.full((h, w, 1), 0.8)], axis=-1
    )
    unit_dirs = raw_dirs / np.linalg.norm(raw_dirs, axis=-1, keepdims=True)
    # Parallel ray (dz = 0) at (0, 1) and backward ray (dz < 0 while z > oz) at (0, 2)
    unit_dirs[0, 1] = [1.0, 0.0, 0.0]
    unit_dirs[0, 2] = [0.0, 0.0, -1.0]
    depth2 = rng.uniform(1.5, 5.0, size=(h, w)).astype(np.float64)
    write_ray_grid(
        tmp_path,
        ray_grid_id="rg_img2",
        binding=RayGridBinding(scope="image", camera_id=1, image_id=2),
        pixel_domain=dom,
        rays=unit_dirs,
        ray_encoding="unit_xyz",
        origins=origins2,
        dtype="float64",
    )
    write_unified_point_map(
        tmp_path,
        image_id=2,
        camera_id=1,
        ray_grid_id="rg_img2",
        pixel_domain=dom,
        depth=depth2,
        rgb=np.full((h, w, 3), 123, dtype=np.uint8),
        dtype="float64",
    )

    assert validate_point_maps(tmp_path, base_model=base, check_arrays=True) == []
    assert model.validate_full(tmp_path) == []

    # Verify Frame 1 exact non-central z_normalized intersection: P = o + (z - oz) * (rx, ry, 1)
    pm1, rg1 = read_point_map_with_ray_grid(tmp_path, 1, base_model=base)
    assert rg1 is not None and rg1.meta.ray_grid_id == "rg_img1"
    xyz1, ok1 = lift_point_map_to_local_xyz(pm1, ray_grid=rg1)
    assert not ok1[0, 0]
    assert np.all(ok1.ravel()[1:])
    dz1 = depth1 - origins1[..., 2]
    expected1 = np.stack(
        [origins1[..., 0] + dz1 * rays1[..., 0], origins1[..., 1] + dz1 * rays1[..., 1], depth1],
        axis=-1,
    )
    assert np.allclose(xyz1[ok1], expected1[ok1], atol=1e-12)

    # Verify Frame 2 exact non-central unit_xyz intersection: P = o + ((z - oz) / dz) * d
    pm2, rg2 = read_point_map_with_ray_grid(tmp_path, 2, base_model=base)
    assert rg2 is not None and rg2.meta.ray_grid_id == "rg_img2"
    xyz2, ok2 = lift_point_map_to_local_xyz(pm2, ray_grid=rg2)
    assert not ok2[0, 1]  # parallel ray rejected
    assert not ok2[0, 2]  # negative-t ray rejected
    t2 = (depth2[ok2] - origins2[ok2, 2]) / unit_dirs[ok2, 2]
    expected2 = origins2[ok2] + t2[:, None] * unit_dirs[ok2]
    assert np.allclose(xyz2[ok2], expected2, atol=1e-12)
    assert np.allclose(xyz2[ok2, 2], depth2[ok2], atol=1e-12)

    # World lifting check on Frame 2
    w_xyz2, w_ok2 = lift_point_map_to_world_xyz(pm2, base.images[2], ray_grid=rg2)
    assert np.array_equal(w_ok2, ok2)
    pt_w, pt_ok = lift_point_map_pixels_world_xyz(pm2, base.images[2], [2.0, 2.0], ray_grid=rg2)
    assert pt_ok and np.allclose(pt_w, w_xyz2[2, 2], atol=1e-12)

    # Cross-frame ray_grid misuse MUST be rejected
    with pytest.raises(ValueError, match="references ray_grid_id"):
        lift_point_map_to_local_xyz(pm1, ray_grid=rg2)

    # Silent fallback to COLMAP camera when ray_grid_id is declared MUST be rejected
    with pytest.raises(ValueError, match="silent fallback"):
        lift_point_map_to_local_xyz(pm1, camera=base.cameras[1])


def test_decoupling_no_implicit_domain_and_xyz_independent_of_ray_grid(tmp_path):
    h, w = 4, 6
    cam = Camera(id=1, model="PINHOLE", width=w, height=h, params=[10.0, 10.0, 3.0, 2.0])
    dom_a = PixelDomain.identity(w, h, pixel_convention="integer_center", domain_id="raw")
    dom_b = PixelDomain.identity(w, h, pixel_convention="integer_center", domain_id="undistorted")
    dom_c = PixelDomain.identity(w, h, pixel_convention="colmap_half_pixel", domain_id="raw")

    write_ray_grid(
        tmp_path,
        ray_grid_id="rg_a",
        binding=RayGridBinding(scope="camera", camera_id=1),
        pixel_domain=dom_a,
        rays=np.zeros((h, w, 2), dtype=np.float32),
    )

    # Same (H, W) but different domain_id -> REJECTED!
    with pytest.raises(ValueError, match="pixel_domain mismatch"):
        write_unified_point_map(
            tmp_path,
            image_id=1,
            camera_id=1,
            ray_grid_id="rg_a",
            pixel_domain=dom_b,
            depth=np.ones((h, w), dtype=np.float32),
        )

    # Same (H, W) but different pixel_convention -> REJECTED!
    with pytest.raises(ValueError, match="pixel_domain mismatch"):
        write_unified_point_map(
            tmp_path,
            image_id=1,
            camera_id=1,
            ray_grid_id="rg_a",
            pixel_domain=dom_c,
            depth=np.ones((h, w), dtype=np.float32),
        )

    # D without ray_grid_id refuses implicit binding to a passed ray_grid
    write_unified_point_map(
        tmp_path,
        image_id=2,
        camera_id=1,
        pixel_domain=dom_a,
        depth=np.ones((h, w), dtype=np.float32),
    )
    pm2, rg_none = read_point_map_with_ray_grid(tmp_path, 2)
    assert rg_none is None
    rg_a = ray_depth.read_ray_grid(tmp_path, "rg_a")
    with pytest.raises(ValueError, match="refusing implicit binding"):
        lift_point_map_to_local_xyz(pm2, ray_grid=rg_a)
    # Works cleanly with matching PINHOLE camera
    xyz2, ok2 = lift_point_map_to_local_xyz(pm2, camera=cam)
    assert np.all(ok2)

    # XYZ-only point_map forbids ray_grid_id and lifts without ray_grid or camera
    xyz_dir = tmp_path / "xyz_only"
    xyz = np.ones((h, w, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="XYZ-only"):
        write_unified_point_map(
            xyz_dir,
            image_id=1,
            camera_id=1,
            ray_grid_id="rg_a",
            pixel_domain=dom_a,
            xyz=xyz,
            check_ray_grid=False,
        )
    write_unified_point_map(xyz_dir, image_id=1, pixel_domain=dom_a, xyz=xyz)
    pm_xyz, rg_xyz = read_point_map_with_ray_grid(xyz_dir, 1)
    assert rg_xyz is None
    lifted, ok = lift_point_map_to_local_xyz(pm_xyz)
    assert np.all(ok) and np.allclose(lifted, xyz)


# --------------------------------------------------------------------------- #
# 6. XYZ + D consistency policy (strict / prefer_xyz / prefer_depth)
# --------------------------------------------------------------------------- #
def test_xyz_depth_consistency_policies(tmp_path):
    h, w = 4, 4
    cam = Camera(id=1, model="PINHOLE", width=w, height=h, params=[10.0, 10.0, 2.0, 2.0])
    dom = PixelDomain.identity(w, h)
    depth = np.full((h, w), 2.5, dtype=np.float32)
    xyz_match = _pinhole_xyz(cam, depth.astype(np.float64), dom).astype(np.float32)
    depth_mismatch = np.full((h, w), 3.0, dtype=np.float32)

    # 1. Default strict rejects mismatch (e.g. accidental ray_distance stored in D)
    with pytest.raises(ValueError, match="disagree"):
        write_unified_point_map(
            tmp_path / "strict_fail",
            image_id=1,
            camera_id=1,
            pixel_domain=dom,
            xyz=xyz_match,
            depth=depth_mismatch,
        )

    # 2. Strict succeeds when D == Z within tolerance
    d_strict = tmp_path / "strict_ok"
    write_unified_point_map(
        d_strict,
        image_id=1,
        camera_id=1,
        pixel_domain=dom,
        xyz=xyz_match,
        depth=depth,
    )
    assert validate_point_maps(d_strict, check_arrays=True) == []
    with read_point_map(d_strict, 1) as pm:
        assert pm.meta.xyz_depth_consistency == "strict"
        lifted, ok = lift_point_map_to_local_xyz(pm)
        assert np.all(ok) and np.allclose(lifted, xyz_match, atol=1e-6)

    # 3. prefer_xyz allows intentional discrepancy, lifts XYZ by default, emits WARNING on validate
    d_px = tmp_path / "prefer_xyz"
    write_unified_point_map(
        d_px,
        image_id=1,
        camera_id=1,
        pixel_domain=dom,
        xyz=xyz_match,
        depth=depth_mismatch,
        xyz_depth_consistency="prefer_xyz",
    )
    probs_px = validate_point_maps(d_px, check_arrays=True)
    assert validate.exit_code(probs_px) == 0
    assert any(p.code == "point_map.xyz_depth_mismatch" for p in probs_px)
    with read_point_map(d_px, 1) as pm:
        lifted_auto, _ = lift_point_map_to_local_xyz(pm)
        assert np.allclose(lifted_auto[..., 2], 2.5, atol=1e-6)
        lifted_d, _ = lift_point_map_to_local_xyz(pm, camera=cam, source="depth")
        assert np.allclose(lifted_d[..., 2], 3.0, atol=1e-6)

    # 4. prefer_depth lifts from D on source="auto" (requiring camera/ray_grid), emits WARNING
    d_pd = tmp_path / "prefer_depth"
    write_unified_point_map(
        d_pd,
        image_id=1,
        camera_id=1,
        pixel_domain=dom,
        xyz=xyz_match,
        depth=depth_mismatch,
        xyz_depth_consistency="prefer_depth",
    )
    probs_pd = validate_point_maps(d_pd, check_arrays=True)
    assert validate.exit_code(probs_pd) == 0
    assert any(p.code == "point_map.xyz_depth_mismatch" for p in probs_pd)
    with read_point_map(d_pd, 1) as pm:
        with pytest.raises(ValueError, match="Camera"):
            lift_point_map_to_local_xyz(pm)
        lifted_auto, _ = lift_point_map_to_local_xyz(pm, camera=cam)
        assert np.allclose(lifted_auto[..., 2], 3.0, atol=1e-6)
        lifted_xyz, _ = lift_point_map_to_local_xyz(pm, source="xyz")
        assert np.allclose(lifted_xyz[..., 2], 2.5, atol=1e-6)


# --------------------------------------------------------------------------- #
# 7. Historical compatibility: legacy v0 .npy + legacy v1 depth_maps (.c4dep)
# --------------------------------------------------------------------------- #
def test_legacy_v0_npy_read_compat_and_overwrite_protection(tmp_path):
    h, w = 4, 6
    xyz = np.arange(h * w * 3, dtype=np.dtype("<f4")).reshape(h, w, 3) + np.float32(1.0)
    xyz[0, 0, :] = np.nan
    point_map.write_point_map(tmp_path, 1, xyz, meters_per_unit=1.0)

    # Unified manifest & reader transparently adapt v0 .npy
    manifest = load_point_maps_manifest(tmp_path, include_legacy=True)
    assert manifest.source_format == "legacy_v0_npy"
    assert manifest.point_maps[1].fields == ("X", "Y", "Z")
    with read_point_map(tmp_path, 1, mmap_mode="r") as pm:
        assert pm.meta.source_format == "legacy_v0_npy"
        assert np.array_equal(pm.xyz, xyz, equal_nan=True)
        eff = pm.effective_valid_mask()
        assert not eff[0, 0] and int(eff.sum()) == h * w - 1

    # ray_depth legacy hooks recognize v0 point_maps.json directly!
    rep = detect_legacy_point_maps(tmp_path)
    assert rep.layout_known is True
    view = read_legacy_point_map(tmp_path, 1)
    assert np.array_equal(view.local_xyz, xyz, equal_nan=True)
    assert not view.valid_mask[0, 0]

    # Unified writer REFUSES to overwrite legacy v0 point_maps.json
    with pytest.raises(ValueError, match="refusing to overwrite legacy v0"):
        write_unified_point_map(
            tmp_path,
            image_id=2,
            pixel_domain=PixelDomain.identity(w, h),
            depth=np.ones((h, w), dtype=np.float32),
        )


def test_legacy_v1_depth_map_read_compat_and_ray_distance_guard(tmp_path):
    h, w = 4, 5
    dom = PixelDomain.identity(w, h)
    write_ray_grid(
        tmp_path,
        ray_grid_id="cam_1",
        binding=RayGridBinding(scope="camera", camera_id=1),
        pixel_domain=dom,
        rays=np.zeros((h, w, 2), dtype=np.float32),
    )
    dep_z = np.full((h, w), 4.0, dtype=np.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        write_depth_map(
            tmp_path,
            image_id=1,
            camera_id=1,
            ray_grid_id="cam_1",
            depth_kind="z_depth",
            pixel_domain=dom,
            values=dep_z,
        )
        write_depth_map(
            tmp_path,
            image_id=2,
            camera_id=1,
            ray_grid_id="cam_1",
            depth_kind="ray_distance",
            pixel_domain=dom,
            values=dep_z,
        )
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)

    manifest = load_point_maps_manifest(tmp_path, include_legacy=True)
    assert manifest.source_format == "legacy_v1_depth_map"
    assert 1 in manifest.point_maps
    assert 2 in manifest.skipped_legacy_image_ids

    # Image 1 (z_depth) adapts seamlessly + lifts with its ray_grid
    pm1, rg1 = read_point_map_with_ray_grid(tmp_path, 1)
    assert rg1 is not None and pm1.meta.source_format == "legacy_v1_depth_map"
    xyz1, ok1 = lift_point_map_to_local_xyz(pm1, ray_grid=rg1)
    assert np.all(ok1) and np.allclose(xyz1[..., 2], 4.0)

    # Image 2 (ray_distance) is explicitly rejected rather than misinterpreted as z_depth
    with pytest.raises(ValueError, match="ray_distance"):
        read_point_map(tmp_path, 2)


# --------------------------------------------------------------------------- #
# 8. Pi4 converter emits unified point_map only (never standalone depth_map)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("fields", ["D", "RGBD", "XYZ", "XYZRGB", "XYZD"])
def test_pi4_converter_to_unified_point_map(tmp_path, fields):
    h, w = 6, 8
    base = _make_base_model(tmp_path, width=w, height=h)
    dom = PixelDomain.identity(w, h, pixel_convention="integer_center")
    rng = np.random.default_rng(7)
    xyz = np.stack(
        [
            rng.uniform(-1.0, 1.0, size=(h, w)),
            rng.uniform(-1.0, 1.0, size=(h, w)),
            rng.uniform(2.0, 6.0, size=(h, w)),
        ],
        axis=-1,
    ).astype(np.float32)
    rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    frame = Pi4LocalXyzFrame(image_id=1, camera_id=1, local_xyz=xyz, pixel_domain=dom, rgb=rgb)

    out_dir = tmp_path / f"out_{fields}"
    manifest = convert_pi4_sequence_to_point_map(out_dir, [frame], fields=fields, base_model=base)
    assert not (out_dir / "depth_maps.json").exists()
    assert (out_dir / "point_maps.json").is_file()
    raw = json.loads((out_dir / "point_maps.json").read_text(encoding="utf-8"))
    assert raw["extension"] == POINT_MAP_EXT_NAME
    assert raw["version"] == POINT_MAP_MANIFEST_VERSION
    assert 1 in manifest.point_maps

    pm, rg = read_point_map_with_ray_grid(out_dir, 1, base_model=base)
    if fields in ("D", "RGBD"):
        assert rg is not None
        lifted, ok = lift_point_map_to_local_xyz(pm, ray_grid=rg)
    else:
        assert rg is None
        assert not (out_dir / "ray_grids.json").exists()
        lifted, ok = lift_point_map_to_local_xyz(pm)
    assert np.all(ok)
    assert np.allclose(lifted, xyz, atol=1e-5)
    assert validate_point_maps(out_dir, base_model=base, check_arrays=True) == []


# --------------------------------------------------------------------------- #
# 9. Bounded per-image random access (only requested .c4pm is opened)
# --------------------------------------------------------------------------- #
def test_per_image_random_access_opens_only_requested_c4pm(tmp_path):
    h, w = 4, 4
    dom = PixelDomain.identity(w, h)
    for iid in (1, 2, 3):
        write_unified_point_map(
            tmp_path,
            image_id=iid,
            pixel_domain=dom,
            xyz=np.full((h, w, 3), float(iid), dtype=np.float32),
        )
    # Corrupt image 3 payload on disk; reading image 2 must NOT touch image 3!
    (tmp_path / "point_maps" / "image_3.c4pm").write_bytes(b"CORRUPT")
    with read_point_map(tmp_path, 2, mmap_mode="r") as pm2:
        assert math.isclose(float(pm2.xyz[0, 0, 0]), 2.0)
    assert POINT_MAP_MAGIC == b"C4DPMAP\x00"


# --------------------------------------------------------------------------- #
# 10. Observation identity & independent per-point_map time centers
# --------------------------------------------------------------------------- #
def test_point_map_explicit_inherited_missing_none_times_and_precedence(tmp_path):
    h, w = 4, 4
    dom = PixelDomain.identity(w, h)
    base = _make_base_model(
        tmp_path,
        width=w,
        height=h,
        images={
            1: Image(1, "f1.png", 1, [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [], []),
            2: Image(2, "f2.png", 1, [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [], []),
            3: Image(3, "f3.png", 1, [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [], []),
            4: Image(4, "f4.png", 1, [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [], []),
            5: Image(5, "f5.png", 1, [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [], []),
        },
    )
    # Image 1, 2, 3, 5 carry image timestamps; image 4 is deliberately absent from times.bin.
    t_epoch = 1_700_000_000_000_000_000
    sidecar.write_times_bin(
        tmp_path / "times.bin",
        {
            1: t_epoch + 100_000_000,
            2: t_epoch + 200_000_000,
            3: t_epoch + 300_000_000,
            5: t_epoch + 500_000_000,
        },
    )
    sidecar.write_time_meta(
        tmp_path / "time_meta.json",
        {
            "colmap4d_spec": "1.0",
            "time_unit": "ns",
            "time_convention": "mid_exposure",
            "clock_domain": "utc_ntp",
        },
    )
    xyz = np.ones((h, w, 3), dtype=np.float32)

    # Image 1: inherits associated image time
    write_unified_point_map(
        tmp_path,
        image_id=1,
        camera_id=1,
        pixel_domain=dom,
        xyz=xyz,
        manifest_clock_domain="utc_ntp",
        manifest_time_convention="mid_exposure",
    )
    # Image 2: explicit independent time center DIFFERING from image 2 time (+25 ms shift)
    write_unified_point_map(
        tmp_path,
        image_id=2,
        camera_id=1,
        pixel_domain=dom,
        xyz=xyz,
        time_ns=t_epoch + 225_000_000,
        clock_domain="utc_ntp",
        time_convention="window_center",
    )
    # Image 3: explicit time_source="none" -> MUST NOT inherit image 3's timestamp or default to 0
    write_unified_point_map(
        tmp_path,
        image_id=3,
        camera_id=1,
        pixel_domain=dom,
        xyz=xyz,
        time_source="none",
    )
    # Image 4: inherit_image, but image 4 is absent from times.bin -> resolves to missing (None)
    write_unified_point_map(
        tmp_path,
        image_id=4,
        camera_id=1,
        pixel_domain=dom,
        xyz=xyz,
        time_source="inherit_image",
    )
    # Image 5: explicit time_ns inheriting manifest default clock_domain/time_convention
    write_unified_point_map(
        tmp_path,
        image_id=5,
        camera_id=1,
        pixel_domain=dom,
        xyz=xyz,
        time_ns=t_epoch + 500_000_000,
    )

    resolved = resolve_point_maps_times(tmp_path, base_model=base)
    assert resolved[1].observation_identity == (1, 1)
    assert resolved[1].source == "inherited_image"
    assert resolved[1].time_ns == t_epoch + 100_000_000
    assert resolved[1].clock_domain == "utc_ntp"
    assert resolved[1].differs_from_image_time is False

    # Explicit point_map time wins over image time and flags differs_from_image_time=True
    assert resolved[2].source == "explicit"
    assert resolved[2].time_ns == t_epoch + 225_000_000
    assert resolved[2].image_time_ns == t_epoch + 200_000_000
    assert resolved[2].clock_domain == "utc_ntp"
    assert resolved[2].time_convention == "window_center"
    assert resolved[2].domain_matches_image is True
    assert resolved[2].differs_from_image_time is True

    # Explicitly untimed != missing != 0
    assert resolved[3].source == "none"
    assert resolved[3].time_ns is None
    assert resolved[3].image_time_ns == t_epoch + 300_000_000
    assert rebase_point_map_time_seconds_f32(resolved[3], t_epoch) is None

    # Inherit requested but image absent from times.bin -> missing (None, NOT 0)
    assert resolved[4].source == "missing"
    assert resolved[4].time_ns is None
    assert rebase_point_map_time_seconds_f32(resolved[4], t_epoch) is None

    # Explicit time matching image time inherits manifest default clock_domain/time_convention
    assert resolved[5].source == "explicit"
    assert resolved[5].time_ns == t_epoch + 500_000_000
    assert resolved[5].clock_domain == "utc_ntp"
    assert resolved[5].time_convention == "mid_exposure"
    assert resolved[5].differs_from_image_time is False

    # Rebase & derived t0_ns on the shared utc_ntp domain
    t0 = point_maps_t0_ns(resolved)
    assert t0 == t_epoch + 100_000_000
    assert rebase_point_map_time_seconds_f32(
        resolved[1], t0, expected_clock_domain="utc_ntp"
    ) == pytest.approx(0.0)
    assert rebase_point_map_time_seconds_f32(
        resolved[2], t0, expected_clock_domain="utc_ntp"
    ) == pytest.approx(0.125)
    assert rebase_point_map_time_seconds_f32(
        resolved[5], t0, expected_clock_domain="utc_ntp"
    ) == pytest.approx(0.4)

    # Validation: no errors; only image 4 (inherit_image missing from times) emits a warning;
    # image 2 (explicit independent time on same domain) emits ZERO warnings.
    probs = validate_point_maps(tmp_path, base_model=base, check_arrays=False)
    assert validate.exit_code(probs) == 0
    codes = [p.code for p in probs]
    assert codes == ["point_map.inherited_image_time_missing"]

    # Loaded PointMap object surfaces observation_identity & time attributes directly
    with read_point_map(tmp_path, 2, base_model=base) as pm2:
        assert pm2.observation_identity == (2, 1)
        assert pm2.time_ns == t_epoch + 225_000_000
        assert pm2.time_source == "explicit"
        assert pm2.clock_domain == "utc_ntp"
        assert pm2.time_convention == "window_center"


def test_point_map_clock_domain_non_merging_dangling_and_zero_time(tmp_path):
    h, w = 4, 4
    dom = PixelDomain.identity(w, h)
    base = _make_base_model(
        tmp_path,
        width=w,
        height=h,
        images={
            1: Image(1, "v1_f1.png", 1, [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [], []),
            2: Image(2, "v2_f1.png", 1, [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [], []),
            3: Image(3, "v3_f1.png", 1, [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [], []),
        },
    )
    sidecar.write_times_bin(tmp_path / "times.bin", {1: 1000, 2: 2000})
    sidecar.write_time_meta(
        tmp_path / "time_meta.json",
        {
            "colmap4d_spec": "1.0",
            "time_unit": "ns",
            "time_convention": "mid_exposure",
            "clock_domain": "video_a:pts",
        },
    )
    xyz = np.ones((h, w, 3), dtype=np.float32)

    # Image 1: explicit time_ns=0 on video_a:pts (0 is a real timestamp, NOT missing!)
    write_unified_point_map(
        tmp_path,
        image_id=1,
        camera_id=1,
        pixel_domain=dom,
        xyz=xyz,
        time_ns=0,
        clock_domain="video_a:pts",
        time_convention="mid_exposure",
    )
    # Image 2: explicit time on a DIFFERENT clock domain (video_b:pts)
    write_unified_point_map(
        tmp_path,
        image_id=2,
        camera_id=1,
        pixel_domain=dom,
        xyz=xyz,
        time_ns=500,
        clock_domain="video_b:pts",
        time_convention="mid_exposure",
    )
    # Image 3: explicit time with UNDECLARED clock_domain (must NOT copy time_meta's video_a:pts)
    write_unified_point_map(
        tmp_path,
        image_id=3,
        camera_id=1,
        pixel_domain=dom,
        xyz=xyz,
        time_ns=700,
    )
    # Image 99: dangling image with an earlier negative timestamp on video_a:pts
    write_unified_point_map(
        tmp_path,
        image_id=99,
        camera_id=1,
        pixel_domain=dom,
        xyz=xyz,
        time_ns=-999_999,
        clock_domain="video_a:pts",
    )

    resolved = resolve_point_maps_times(tmp_path, base_model=base)
    assert 99 not in resolved  # dangling dropped when base_model provided
    assert resolved[1].time_ns == 0 and resolved[1].source == "explicit"
    assert resolved[2].clock_domain == "video_b:pts"
    assert resolved[2].domain_matches_image is False
    assert resolved[3].clock_domain is None  # never silently copied from time_meta

    # Refuses to compute a single t0_ns across mixed clock domains!
    with pytest.raises(ValueError, match="distinct clock domains"):
        point_maps_t0_ns(resolved)

    # Partitioning by clock_domain keeps every domain isolated and derives exact per-domain t0
    grouped = group_point_map_times_by_clock_domain(resolved)
    assert set(grouped.keys()) == {"video_a:pts", "video_b:pts", None}
    assert point_maps_t0_ns(resolved, clock_domain="video_a:pts") == 0
    assert point_maps_t0_ns(resolved, clock_domain="video_b:pts") == 500

    # Cross-domain rebase is explicitly rejected
    with pytest.raises(ValueError, match="refusing cross-domain rebase"):
        rebase_point_map_time_seconds_f32(resolved[2], 0, expected_clock_domain="video_a:pts")

    # Validation surfaces all three warnings clearly without crashing
    probs = validate_point_maps(tmp_path, base_model=base)
    codes = {p.code for p in probs}
    assert "point_map.clock_domain_differs_from_model" in codes
    assert "point_map.time_clock_domain_absent" in codes
    assert "point_map.mixed_clock_domains" in codes
    assert "point_map.dangling_image" in codes


def test_point_map_time_validation_guards_and_backward_compat(tmp_path, monkeypatch):
    h, w = 4, 4
    dom = PixelDomain.identity(w, h)
    xyz = np.ones((h, w, 3), dtype=np.float32)

    # Reject bool, float, out-of-range int64, and contradictory time_source combinations
    for bad_t in (True, 1.5, "100", 1 << 63, -(1 << 63) - 1):
        with pytest.raises(ValueError):
            PointMapMeta(
                image_id=1,
                path="point_maps/image_1.c4pm",
                fields=("X", "Y", "Z"),
                pixel_domain=dom,
                time_ns=bad_t,
            )

    with pytest.raises(ValueError, match="time_ns is required"):
        PointMapMeta(
            image_id=1,
            path="point_maps/image_1.c4pm",
            fields=("X", "Y", "Z"),
            pixel_domain=dom,
            time_source="explicit",
            time_ns=None,
        )
    with pytest.raises(ValueError, match="time_ns must be None"):
        PointMapMeta(
            image_id=1,
            path="point_maps/image_1.c4pm",
            fields=("X", "Y", "Z"),
            pixel_domain=dom,
            time_source="none",
            time_ns=0,
        )
    with pytest.raises(ValueError, match="time_ns must be None"):
        PointMapMeta(
            image_id=1,
            path="point_maps/image_1.c4pm",
            fields=("X", "Y", "Z"),
            pixel_domain=dom,
            time_source="inherit_image",
            time_ns=123,
        )
    with pytest.raises(ValueError, match="clock_domain"):
        PointMapMeta(
            image_id=1,
            path="point_maps/image_1.c4pm",
            fields=("X", "Y", "Z"),
            pixel_domain=dom,
            time_source="none",
            clock_domain="utc_ntp",
        )

    # Boundary signed int64 values roundtrip cleanly
    d_bounds = tmp_path / "int64_bounds"
    write_unified_point_map(
        d_bounds,
        image_id=1,
        pixel_domain=dom,
        xyz=xyz,
        time_ns=-(1 << 63),
        clock_domain="monotonic",
    )
    write_unified_point_map(
        d_bounds,
        image_id=2,
        pixel_domain=dom,
        xyz=xyz,
        time_ns=(1 << 63) - 1,
        clock_domain="monotonic",
    )
    m_bounds = load_point_maps_manifest(d_bounds)
    assert m_bounds.point_maps[1].time_ns == -(1 << 63)
    assert m_bounds.point_maps[2].time_ns == (1 << 63) - 1

    # Conflicting manifest_clock_domain on upsert rejected
    d_mconf = tmp_path / "mconf"
    write_unified_point_map(
        d_mconf,
        image_id=1,
        pixel_domain=dom,
        xyz=xyz,
        manifest_clock_domain="domain_a",
    )
    with pytest.raises(ValueError, match="never merge distinct clock domains"):
        write_unified_point_map(
            d_mconf,
            image_id=2,
            pixel_domain=dom,
            xyz=xyz,
            manifest_clock_domain="domain_b",
        )

    # Backward compatibility: pre-timestamp v2 manifest (like 7bb13fd without time_* keys)
    d_old_v2 = tmp_path / "old_v2"
    write_unified_point_map(d_old_v2, image_id=1, camera_id=1, pixel_domain=dom, xyz=xyz)
    pm_json = d_old_v2 / "point_maps.json"
    raw = json.loads(pm_json.read_text(encoding="utf-8"))
    raw.pop("time_unit", None)
    raw["point_maps"]["1"].pop("time_source", None)
    pm_json.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    sidecar.write_times_bin(d_old_v2 / "times.bin", {1: 42_000_000})
    sidecar.write_time_meta(
        d_old_v2 / "time_meta.json",
        {"time_convention": "mid_exposure", "clock_domain": "cam_pts"},
    )

    # Verify zero-dep resolution works with NumPy blocked
    real_import = builtins.__import__

    def _block_numpy(name, *args, **kwargs):
        if name == "numpy" or name.startswith("numpy."):
            raise ImportError("blocked numpy")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_numpy)
    old_m = load_point_maps_manifest(d_old_v2)
    assert old_m.point_maps[1].time_source == "inherit_image"
    assert old_m.point_maps[1].time_ns is None
    rt = resolve_point_map_time(old_m.point_maps[1], manifest=old_m, model_dir=d_old_v2)
    assert rt.source == "inherited_image"
    assert rt.time_ns == 42_000_000
    assert rt.clock_domain == "cam_pts"
    assert point_maps_t0_ns({1: rt}) == 42_000_000
