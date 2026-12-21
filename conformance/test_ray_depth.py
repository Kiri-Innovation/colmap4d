"""Conformance, security, geometry, and numerical tests for the ray_grid + depth_map extension."""

from __future__ import annotations

import importlib.util
import json
import os
import struct
import sys
from pathlib import Path

import pytest

import colmap4d
from colmap4d import model, ray_depth, validate
from colmap4d.colmap_io import (
    BaseModel,
    Camera,
    Image,
    Point3D,
    write_cameras_bin,
    write_images_bin,
    write_points3D_bin,
)
from colmap4d.convert.pi4_local_xyz import (
    PI4_DERIVED_PROVENANCE,
    Pi4LocalXyzFrame,
    convert_pi4_frame_local_xyz,
    convert_pi4_sequence_local_xyz,
)
from colmap4d.ray_depth import (
    DEPTH_MAP_MAGIC,
    DEPTH_MAPS_JSON,
    RAY_GRID_MAGIC,
    RAY_GRIDS_JSON,
    LegacyPointMapLayoutUnavailableError,
    LegacyPointMapView,
    PixelDomain,
    RayGridBinding,
    colmap_to_opencv_xy,
    depth_map_to_ray_distance,
    depth_map_to_z_depth,
    detect_legacy_point_maps,
    lift_depth_to_local_xyz,
    lift_depth_to_world_xyz,
    lift_pixels_local_xyz,
    lift_pixels_world_xyz,
    load_ray_depth_manifests,
    local_xyz_to_ray_depth,
    local_xyz_to_world_xyz,
    opencv_to_colmap_xy,
    qvec_to_rotmat,
    ray_distance_to_z_depth,
    read_depth_map,
    read_depth_map_file,
    read_depth_map_header,
    read_image_ray_depth,
    read_legacy_point_map,
    read_ray_grid,
    read_ray_grid_file,
    read_ray_grid_header,
    unit_xyz_to_z_normalized,
    validate_ray_depth,
    write_depth_map,
    write_depth_map_file,
    write_ray_grid,
    write_ray_grid_file,
    z_depth_to_ray_distance,
    z_normalized_to_unit_xyz,
)


def _write_minimal_base_model(
    model_dir: Path,
    *,
    width: int = 16,
    height: int = 12,
    extra_camera: bool = False,
) -> BaseModel:
    cameras = {1: Camera(1, "PINHOLE", width, height, [12.0, 12.0, width / 2.0, height / 2.0])}
    if extra_camera:
        cameras[2] = Camera(2, "PINHOLE", width, height, [14.0, 14.0, width / 2.0, height / 2.0])
    q2 = [0.9659258262890683, 0.0, 0.25881904510252074, 0.0]
    images = {
        1: Image(1, "f1.png", 1, [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [], []),
        2: Image(2, "f2.png", 1, q2, [0.5, -0.2, 0.3], [], []),
    }
    if extra_camera:
        images[3] = Image(3, "c2_f1.png", 2, [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [], [])
    points = {1: Point3D(1, [0.0, 0.0, 2.0], [200, 100, 50], 0.0, [])}
    model_dir.mkdir(parents=True, exist_ok=True)
    write_cameras_bin(model_dir / "cameras.bin", cameras)
    write_images_bin(model_dir / "images.bin", images)
    write_points3D_bin(model_dir / "points3D.bin", points)
    return BaseModel(cameras=cameras, images=images, points3D=points)


def _pack_raw_c4ray(
    path: Path,
    *,
    ray_grid_id: str,
    width: int,
    height: int,
    camera_id: int,
    image_id: int = 0,
    scope: str = "camera",
    ray_encoding: str = "z_normalized",
    dtype: str = "float32",
    has_origins: bool = False,
    has_valid_mask: bool = False,
) -> Path:
    """Zero-dep raw binary writer for testing stdlib header/manifest paths without NumPy."""
    id_bytes = ray_grid_id.encode("utf-8")
    pad = (-len(id_bytes)) % 8
    flags = (
        (1 if has_origins else 0) | (2 if has_valid_mask else 0) | (4 if scope == "image" else 0)
    )
    dtype_code = 1 if dtype == "float32" else 2
    enc_code = 1 if ray_encoding == "z_normalized" else 2
    channels = 2 if ray_encoding == "z_normalized" else 3
    elem_size = 4 if dtype == "float32" else 8
    head = struct.pack(
        "<8sHHBBHIIII",
        RAY_GRID_MAGIC,
        1,
        flags,
        dtype_code,
        enc_code,
        len(id_bytes),
        width,
        height,
        camera_id,
        0 if scope == "camera" else image_id,
    )
    pixels = width * height
    payload = b"\x00" * (pixels * channels * elem_size)
    if has_origins:
        payload += b"\x00" * (pixels * 3 * elem_size)
    if has_valid_mask:
        payload += b"\x01" * pixels
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(head + id_bytes + b"\x00" * pad + payload)
    return path


def _pack_raw_c4dep(
    path: Path,
    *,
    image_id: int,
    camera_id: int,
    ray_grid_id: str,
    width: int,
    height: int,
    depth_kind: str = "z_depth",
    dtype: str = "float32",
    has_valid_mask: bool = False,
    has_confidence: bool = False,
) -> Path:
    id_bytes = ray_grid_id.encode("utf-8")
    pad = (-len(id_bytes)) % 8
    flags = (1 if has_valid_mask else 0) | (2 if has_confidence else 0)
    dtype_code = 1 if dtype == "float32" else 2
    kind_code = 1 if depth_kind == "z_depth" else 2
    elem_size = 4 if dtype == "float32" else 8
    head = struct.pack(
        "<8sHHBBHIIII",
        DEPTH_MAP_MAGIC,
        1,
        flags,
        dtype_code,
        kind_code,
        len(id_bytes),
        width,
        height,
        camera_id,
        image_id,
    )
    pixels = width * height
    payload = b"\x00" * (pixels * elem_size)
    if has_confidence:
        payload += b"\x00" * (pixels * elem_size)
    if has_valid_mask:
        payload += b"\x01" * pixels
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(head + id_bytes + b"\x00" * pad + payload)
    return path


# --------------------------------------------------------------------------- #
# 1. Zero-dependency core & version sanity
# --------------------------------------------------------------------------- #
def test_zero_dependency_core_works_without_numpy(tmp_path, monkeypatch):
    """Core imports, manifests, binary headers, validation, and legacy detection need no NumPy."""
    base = _write_minimal_base_model(tmp_path, width=4, height=3)
    _pack_raw_c4ray(
        tmp_path / "ray_grids/cam_1.c4ray",
        ray_grid_id="cam_1",
        width=4,
        height=3,
        camera_id=1,
        scope="camera",
    )
    _pack_raw_c4dep(
        tmp_path / "depth_maps/image_1.c4dep",
        image_id=1,
        camera_id=1,
        ray_grid_id="cam_1",
        width=4,
        height=3,
        depth_kind="z_depth",
    )
    domain = PixelDomain.identity(4, 3, pixel_convention="integer_center")
    ray_depth.write_ray_grids_manifest(
        tmp_path,
        {
            "cam_1": ray_depth.RayGridMeta(
                ray_grid_id="cam_1",
                path="ray_grids/cam_1.c4ray",
                binding=RayGridBinding("camera", 1),
                pixel_domain=domain,
                ray_encoding="z_normalized",
                origin_mode="zero",
                dtype="float32",
                has_valid_mask=False,
            )
        },
        length_unit="meter",
    )
    ray_depth.write_depth_maps_manifest(
        tmp_path,
        {
            1: ray_depth.DepthMapMeta(
                image_id=1,
                camera_id=1,
                ray_grid_id="cam_1",
                path="depth_maps/image_1.c4dep",
                depth_kind="z_depth",
                pixel_domain=domain,
                dtype="float32",
                has_valid_mask=False,
                has_confidence=False,
            )
        },
        length_unit="meter",
    )

    monkeypatch.setitem(sys.modules, "numpy", None)
    assert colmap4d.__version__ == "1.1.0.dev0"
    assert opencv_to_colmap_xy(2.0, 3.0) == (2.5, 3.5)
    assert colmap_to_opencv_xy(2.5, 3.5) == (2.0, 3.0)

    manifests = load_ray_depth_manifests(tmp_path)
    assert "cam_1" in manifests.ray_grids
    assert 1 in manifests.depth_maps
    assert manifests.length_unit == "meter"

    rh = read_ray_grid_header(tmp_path / "ray_grids/cam_1.c4ray")
    dh = read_depth_map_header(tmp_path / "depth_maps/image_1.c4dep")
    assert rh.data_offset % 8 == 0
    assert dh.data_offset % 8 == 0
    assert validate_ray_depth(tmp_path, base_model=base, check_arrays=False) == []
    assert model.validate_full(tmp_path) == []
    assert detect_legacy_point_maps(tmp_path).layout_known is False

    with pytest.raises(ImportError, match="colmap4d\\[arrays\\]"):
        read_ray_grid_file(tmp_path / "ray_grids/cam_1.c4ray")


def test_legacy_point_map_policy_no_writer_and_explicit_gap(tmp_path):
    """SDK exposes no point_map writer and refuses to guess legacy layouts."""
    assert not any("write_point_map" in name for name in dir(colmap4d))
    assert not any("write_point_map" in name for name in dir(ray_depth))

    (tmp_path / "point_maps").mkdir()
    report = detect_legacy_point_maps(tmp_path)
    assert report.layout_known is False
    assert (tmp_path / "point_maps") in report.found_paths
    assert "refuses to guess" in report.gap_reason

    with pytest.raises(LegacyPointMapLayoutUnavailableError):
        read_legacy_point_map(tmp_path, 1)


# --------------------------------------------------------------------------- #
# 2. PixelDomain & OpenCV <-> COLMAP half-pixel mapping
# --------------------------------------------------------------------------- #
def test_pixel_domain_mappings_and_half_pixel_conversions():
    # Identity: integer (u, v) <-> COLMAP (u + 0.5, v + 0.5)
    dom_id = PixelDomain.identity(100, 80, pixel_convention="integer_center")
    assert dom_id.grid_index_to_colmap(0.0, 0.0) == (0.5, 0.5)
    assert dom_id.colmap_to_grid_index(0.5, 0.5) == (0.0, 0.0)
    assert dom_id.grid_index_to_source_colmap(10.0, 20.0) == (10.5, 20.5)
    assert dom_id.source_colmap_to_grid_index(10.5, 20.5) == (10.0, 20.0)

    # Resized (align_corners=False)
    dom_res = PixelDomain.resized(50, 40, 100, 80, align_corners=False)
    assert dom_res.grid_index_to_source_colmap(0.0, 0.0) == pytest.approx((1.0, 1.0))
    assert dom_res.source_colmap_to_grid_index(1.0, 1.0) == pytest.approx((0.0, 0.0))

    # Resized (align_corners=True): first center -> 0.5, last center -> source - 0.5
    dom_ac = PixelDomain.resized(5, 4, 9, 7, align_corners=True)
    assert dom_ac.grid_index_to_source_colmap(0.0, 0.0) == pytest.approx((0.5, 0.5))
    assert dom_ac.grid_index_to_source_colmap(4.0, 3.0) == pytest.approx((8.5, 6.5))
    assert dom_ac.source_colmap_to_grid_index(8.5, 6.5) == pytest.approx((4.0, 3.0))

    # Cropped and resized
    dom_crop = PixelDomain.cropped_and_resized(
        20, 10, 100, 80, crop_x=10.0, crop_y=20.0, crop_w=40.0, crop_h=20.0
    )
    assert dom_crop.grid_index_to_source_colmap(0.0, 0.0) == pytest.approx((11.0, 21.0))
    assert dom_crop.source_colmap_to_grid_index(11.0, 21.0) == pytest.approx((0.0, 0.0))
    assert dom_crop.query_to_grid_index(
        10.5, 20.5, coord_space="source_integer_center"
    ) == pytest.approx((0.0, 0.0))


# --------------------------------------------------------------------------- #
# 3. Array-backed binary layout, validation, security & geometry tests
# --------------------------------------------------------------------------- #
np = pytest.importorskip("numpy")


@pytest.mark.parametrize("ray_grid_id", ["a", "cam_1", "grid1234", "pi4_image_0001"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("ray_encoding", ["z_normalized", "unit_xyz"])
def test_binary_c4ray_and_c4dep_roundtrip_alignment_and_sizes(
    tmp_path, ray_grid_id, dtype, ray_encoding
):
    h, w = 5, 7
    rng = np.random.default_rng(42)
    if ray_encoding == "z_normalized":
        rays = rng.uniform(-0.8, 0.8, size=(h, w, 2)).astype(dtype)
        depth_kind = "z_depth"
    else:
        raw = rng.normal(size=(h, w, 3))
        raw[..., 2] = np.abs(raw[..., 2]) + 0.5
        rays = (raw / np.linalg.norm(raw, axis=-1, keepdims=True)).astype(dtype)
        depth_kind = "ray_distance"
    origins = rng.uniform(-0.1, 0.1, size=(h, w, 3)).astype(dtype)
    mask = np.ones((h, w), dtype=bool)
    mask[0, 0] = False
    rays[0, 0] = 0.0
    depth = rng.uniform(0.5, 5.0, size=(h, w)).astype(dtype)
    depth[0, 0] = 0.0
    conf = rng.uniform(0.1, 1.0, size=(h, w)).astype(dtype)
    conf[0, 0] = 0.0

    rpath = tmp_path / f"{ray_grid_id}.c4ray"
    dpath = tmp_path / f"{ray_grid_id}.c4dep"
    binding = RayGridBinding(scope="image", camera_id=3, image_id=77)
    write_ray_grid_file(
        rpath,
        ray_grid_id=ray_grid_id,
        binding=binding,
        rays=rays,
        ray_encoding=ray_encoding,
        origins=origins,
        valid_mask=mask,
        dtype=dtype,
    )
    write_depth_map_file(
        dpath,
        image_id=77,
        camera_id=3,
        ray_grid_id=ray_grid_id,
        depth_kind=depth_kind,
        values=depth,
        valid_mask=mask,
        confidence=conf,
        dtype=dtype,
    )

    rh, r_out, o_out, rm_out = read_ray_grid_file(rpath)
    dh, d_out, dm_out, c_out = read_depth_map_file(dpath)

    assert rh.data_offset % 8 == 0
    assert dh.data_offset % 8 == 0
    assert rh.ray_grid_id == ray_grid_id
    assert rh.binding == binding
    assert rh.ray_encoding == ray_encoding
    assert rh.origin_mode == "per_pixel"
    assert dh.image_id == 77 and dh.camera_id == 3 and dh.ray_grid_id == ray_grid_id
    assert dh.depth_kind == depth_kind and dh.has_confidence is True
    np.testing.assert_array_equal(r_out, rays)
    np.testing.assert_array_equal(o_out, origins)
    np.testing.assert_array_equal(rm_out, mask)
    np.testing.assert_array_equal(d_out, depth)
    np.testing.assert_array_equal(dm_out, mask)
    np.testing.assert_array_equal(c_out, conf)


def test_binary_corruptions_rejected(tmp_path):
    h, w = 3, 4
    rays = np.zeros((h, w, 2), dtype=np.float32)
    mask = np.ones((h, w), dtype=bool)
    rpath = tmp_path / "ok.c4ray"
    write_ray_grid_file(
        rpath,
        ray_grid_id="cam_1",
        binding=RayGridBinding("camera", 1),
        rays=rays,
        ray_encoding="z_normalized",
        valid_mask=mask,
    )
    raw = rpath.read_bytes()

    # Truncated header / truncated payload / trailing bytes
    for bad in (raw[:10], raw[:-1], raw + b"\x00"):
        p = tmp_path / "bad_size.c4ray"
        p.write_bytes(bad)
        with pytest.raises(ValueError):
            read_ray_grid_header(p)

    # Non-zero alignment padding
    bad_pad = bytearray(raw)
    bad_pad[32 + len("cam_1")] = 0xFF
    p = tmp_path / "bad_pad.c4ray"
    p.write_bytes(bytes(bad_pad))
    with pytest.raises(ValueError, match="padding"):
        read_ray_grid_header(p)

    # Invalid mask value (2 instead of 0/1)
    bad_mask = bytearray(raw)
    bad_mask[-1] = 2
    p = tmp_path / "bad_mask.c4ray"
    p.write_bytes(bytes(bad_mask))
    with pytest.raises(ValueError, match="0 or 1"):
        read_ray_grid_file(p)

    # Non-unit unit_xyz ray rejected on write
    bad_unit = np.ones((2, 2, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="unit length"):
        write_ray_grid_file(
            tmp_path / "bad_unit.c4ray",
            ray_grid_id="u1",
            binding=RayGridBinding("camera", 1),
            rays=bad_unit,
            ray_encoding="unit_xyz",
        )

    # Non-positive ray_distance rejected
    with pytest.raises(ValueError, match="strictly positive"):
        write_depth_map_file(
            tmp_path / "bad_dist.c4dep",
            image_id=1,
            camera_id=1,
            ray_grid_id="u1",
            depth_kind="ray_distance",
            values=np.array([[1.0, 0.0], [2.0, 3.0]], dtype=np.float32),
        )


def test_path_traversal_symlink_and_input_guards(tmp_path):
    model_dir = tmp_path / "model"
    outside = tmp_path / "outside.c4ray"
    _write_minimal_base_model(model_dir, width=4, height=3)
    rays = np.zeros((3, 4, 2), dtype=np.float32)
    domain = PixelDomain.identity(4, 3)

    # Reject path traversal / absolute / backslash / drive paths
    for bad_path in ("../outside.c4ray", "/etc/passwd", "a\\b.c4ray", "C:a.c4ray", "a/./b.c4ray"):
        with pytest.raises(ValueError, match="unsafe relative path"):
            write_ray_grid(
                model_dir,
                ray_grid_id="cam_1",
                binding=RayGridBinding("camera", 1),
                pixel_domain=domain,
                rays=rays,
                relpath=bad_path,
            )

    # Reject symlink escaping model_dir
    write_ray_grid_file(
        outside,
        ray_grid_id="cam_1",
        binding=RayGridBinding("camera", 1),
        rays=rays,
        ray_encoding="z_normalized",
    )
    (model_dir / "ray_grids").mkdir(parents=True, exist_ok=True)
    os.symlink(outside, model_dir / "ray_grids/escape.c4ray")
    ray_depth.write_ray_grids_manifest(
        model_dir,
        {
            "cam_1": ray_depth.RayGridMeta(
                ray_grid_id="cam_1",
                path="ray_grids/escape.c4ray",
                binding=RayGridBinding("camera", 1),
                pixel_domain=domain,
                ray_encoding="z_normalized",
                origin_mode="zero",
                dtype="float32",
                has_valid_mask=False,
            )
        },
    )
    with pytest.raises(ValueError, match="escapes"):
        read_ray_grid(model_dir, "cam_1")
    problems = validate_ray_depth(model_dir)
    assert any(p.severity == validate.ERROR and "escapes" in p.message for p in problems)

    # Reject bool IDs and invalid ray_grid_id
    with pytest.raises(ValueError):
        RayGridBinding("camera", True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        write_ray_grid(
            model_dir,
            ray_grid_id="../bad",
            binding=RayGridBinding("camera", 1),
            pixel_domain=domain,
            rays=rays,
        )


def test_identity_scope_and_pixel_domain_strictness_no_fallbacks(tmp_path):
    base = _write_minimal_base_model(tmp_path, width=8, height=6, extra_camera=True)
    dom_full = PixelDomain.identity(8, 6, pixel_convention="integer_center")
    rays = np.zeros((6, 8, 2), dtype=np.float32)
    depth = np.full((6, 8), 2.0, dtype=np.float32)

    # 1. Camera-shared grid for camera 1 works for BOTH image 1 and image 2 (both camera 1)
    write_ray_grid(
        tmp_path,
        ray_grid_id="cam_1_shared",
        binding=RayGridBinding("camera", 1),
        pixel_domain=dom_full,
        rays=rays,
    )
    write_depth_map(
        tmp_path,
        image_id=1,
        camera_id=1,
        ray_grid_id="cam_1_shared",
        depth_kind="z_depth",
        pixel_domain=dom_full,
        values=depth,
    )
    write_depth_map(
        tmp_path,
        image_id=2,
        camera_id=1,
        ray_grid_id="cam_1_shared",
        depth_kind="z_depth",
        pixel_domain=dom_full,
        values=depth,
    )
    assert validate_ray_depth(tmp_path, base_model=base, check_arrays=True) == []

    # 2. Image 3 (camera 2) MUST NOT use camera 1's shared ray grid
    with pytest.raises(ValueError, match="does not permit"):
        write_depth_map(
            tmp_path,
            image_id=3,
            camera_id=2,
            ray_grid_id="cam_1_shared",
            depth_kind="z_depth",
            pixel_domain=dom_full,
            values=depth,
        )

    # 3. Image-exclusive ray grid for image 1 MUST NOT be referenced by image 2 (same camera 1!)
    write_ray_grid(
        tmp_path,
        ray_grid_id="img_1_only",
        binding=RayGridBinding("image", 1, image_id=1),
        pixel_domain=dom_full,
        rays=rays,
    )
    with pytest.raises(ValueError, match="does not permit"):
        write_depth_map(
            tmp_path,
            image_id=2,
            camera_id=1,
            ray_grid_id="img_1_only",
            depth_kind="z_depth",
            pixel_domain=dom_full,
            values=depth,
        )

    # 4. Missing ray_grid_id MUST error (never silently fall back to cameras.bin intrinsics!)
    with pytest.raises(ValueError, match="not found"):
        write_depth_map(
            tmp_path,
            image_id=1,
            camera_id=1,
            ray_grid_id="nonexistent_grid",
            depth_kind="z_depth",
            pixel_domain=dom_full,
            values=depth,
        )

    # 5. Same (H, W) shape with DIFFERENT crop/mapping, convention, or domain_id MUST error!
    dom_same_shape_crop = PixelDomain.cropped_and_resized(
        8, 6, 8, 6, crop_x=1.0, crop_y=0.0, crop_w=6.0, crop_h=6.0
    )
    dom_same_shape_colmap = PixelDomain.identity(8, 6, pixel_convention="colmap_half_pixel")
    dom_same_shape_tag = PixelDomain.identity(8, 6, domain_id="undistorted")
    for mismatched in (dom_same_shape_crop, dom_same_shape_colmap, dom_same_shape_tag):
        with pytest.raises(ValueError, match="pixel_domain mismatch"):
            write_depth_map(
                tmp_path,
                image_id=1,
                camera_id=1,
                ray_grid_id="cam_1_shared",
                depth_kind="z_depth",
                pixel_domain=mismatched,
                values=depth,
            )

    # 6. Write dangling ray_grid_id with check_ray_grid=False and confirm read & validate fail!
    write_depth_map(
        tmp_path,
        image_id=3,
        camera_id=2,
        ray_grid_id="missing_grid",
        depth_kind="z_depth",
        pixel_domain=dom_full,
        values=depth,
        check_ray_grid=False,
    )
    with pytest.raises(ValueError, match="missing ray_grid_id"):
        read_image_ray_depth(tmp_path, 3, base_model=base)
    probs = validate_ray_depth(tmp_path, base_model=base)
    assert any(p.code == "depth_map.missing_ray_grid" for p in probs)


def test_per_image_random_access_reads_only_requested_image(tmp_path):
    base = _write_minimal_base_model(tmp_path, width=6, height=4)
    dom = PixelDomain.identity(6, 4)
    rays = np.zeros((4, 6, 2), dtype=np.float32)
    for iid in (1, 2):
        write_ray_grid(
            tmp_path,
            ray_grid_id=f"img_{iid}",
            binding=RayGridBinding("image", 1, image_id=iid),
            pixel_domain=dom,
            rays=rays + iid * 0.1,
        )
        write_depth_map(
            tmp_path,
            image_id=iid,
            camera_id=1,
            ray_grid_id=f"img_{iid}",
            depth_kind="z_depth",
            pixel_domain=dom,
            values=np.full((4, 6), float(iid), dtype=np.float32),
        )
    # Remove image 1's binary files; reading image 2 must still work!
    (tmp_path / "depth_maps/image_1.c4dep").unlink()
    (tmp_path / "ray_grids/img_1.c4ray").unlink()
    rg2, dm2 = read_image_ray_depth(tmp_path, 2, base_model=base)
    assert dm2.meta.image_id == 2
    assert rg2.meta.ray_grid_id == "img_2"
    np.testing.assert_allclose(dm2.values, 2.0)


def test_all_four_ray_depth_combinations_and_parallel_negative_t_rules(tmp_path):
    """Verify non-mixing of ray_distance vs z_depth, non-central origins, and parallel/neg t."""
    dom = PixelDomain.identity(3, 2)
    # Off-axis ray (rx=1.0, ry=0.5, rz=1.0) -> norm = 1.5 exactly!
    rays_zn = np.tile(np.array([1.0, 0.5], dtype=np.float64), (2, 3, 1))
    origins = np.zeros((2, 3, 3), dtype=np.float64)
    origins[1, :] = np.array([0.2, -0.3, 0.4])  # non-central row 1

    z_vals = np.full((2, 3), 2.4, dtype=np.float64)
    # Expected XYZ:
    # row 0 (central, dz=2.4): (2.4, 1.2, 2.4), range = 2.4 * 1.5 = 3.6
    # row 1 (non-central, dz=2.0): (2.2, 0.7, 2.4), range = 2.0 * 1.5 = 3.0
    expected_xyz = np.zeros((2, 3, 3), dtype=np.float64)
    expected_xyz[0, :] = [2.4, 1.2, 2.4]
    expected_xyz[1, :] = [2.2, 0.7, 2.4]
    expected_range = np.array([[3.6, 3.6, 3.6], [3.0, 3.0, 3.0]], dtype=np.float64)

    unit_dirs, u_ok = z_normalized_to_unit_xyz(rays_zn)
    assert np.all(u_ok)
    back_zn, zn_ok = unit_xyz_to_z_normalized(unit_dirs)
    assert np.all(zn_ok)
    np.testing.assert_allclose(back_zn, rays_zn, atol=1e-14)

    # Check all 4 (ray_encoding, depth_kind) combinations match expected_xyz identically
    for idx, (enc, r_arr, kind, d_arr) in enumerate(
        [
            ("z_normalized", rays_zn, "z_depth", z_vals),
            ("z_normalized", rays_zn, "ray_distance", expected_range),
            ("unit_xyz", unit_dirs, "z_depth", z_vals),
            ("unit_xyz", unit_dirs, "ray_distance", expected_range),
        ],
        start=1,
    ):
        rg_id = f"rg_{idx}"
        write_ray_grid(
            tmp_path,
            ray_grid_id=rg_id,
            binding=RayGridBinding("image", 1, image_id=idx),
            pixel_domain=dom,
            rays=r_arr,
            ray_encoding=enc,
            origins=origins,
            dtype="float64",
        )
        write_depth_map(
            tmp_path,
            image_id=idx,
            camera_id=1,
            ray_grid_id=rg_id,
            depth_kind=kind,
            pixel_domain=dom,
            values=d_arr,
            dtype="float64",
        )
        rg, dm = read_image_ray_depth(tmp_path, idx)
        xyz, ok = lift_depth_to_local_xyz(dm, rg)
        assert np.all(ok)
        np.testing.assert_allclose(xyz, expected_xyz, atol=1e-12)
        t_out, t_ok = depth_map_to_ray_distance(dm, rg)
        z_out, z_ok = depth_map_to_z_depth(dm, rg)
        assert np.all(t_ok) and np.all(z_ok)
        np.testing.assert_allclose(t_out, expected_range, atol=1e-12)
        np.testing.assert_allclose(z_out, z_vals, atol=1e-12)
        # Ensure ray_distance != z_depth off-axis!
        assert not np.allclose(t_out, z_out)

    # Parallel & negative-t handling for unit_xyz + z_depth:
    # (0,0): parallel dz=0 -> INVALID
    # (0,1): near-parallel dz=1e-7 < 1e-6 -> INVALID
    # (0,2): backward ray dz=-0.5 with z=2.0 > oz=0 -> t=-4.0 < 0 -> INVALID
    # (1,0): forward ray dz=+0.5 with z=0.2 <= oz=0.5 -> t=-0.6 < 0 -> INVALID
    # (1,1): forward ray dz=+0.5 with z=2.5 > oz=0.5 -> t=+4.0 > 0 -> VALID
    # (1,2): backward panoramic ray dz=-0.5 with z=-1.5 < oz=0.5 -> t=+4.0 > 0 -> VALID
    dirs = np.array(
        [
            [[1.0, 0.0, 0.0], [np.sqrt(1 - 1e-14), 0.0, 1e-7], [np.sqrt(0.75), 0.0, -0.5]],
            [[np.sqrt(0.75), 0.0, 0.5], [np.sqrt(0.75), 0.0, 0.5], [np.sqrt(0.75), 0.0, -0.5]],
        ],
        dtype=np.float64,
    )
    orig2 = np.zeros((2, 3, 3), dtype=np.float64)
    orig2[1, :, 2] = 0.5
    z2 = np.array([[2.0, 2.0, 2.0], [0.2, 2.5, -1.5]], dtype=np.float64)
    write_ray_grid(
        tmp_path,
        ray_grid_id="edge_unit",
        binding=RayGridBinding("image", 1, image_id=99),
        pixel_domain=dom,
        rays=dirs,
        ray_encoding="unit_xyz",
        origins=orig2,
        dtype="float64",
    )
    write_depth_map(
        tmp_path,
        image_id=99,
        camera_id=1,
        ray_grid_id="edge_unit",
        depth_kind="z_depth",
        pixel_domain=dom,
        values=z2,
        dtype="float64",
    )
    rg_e, dm_e = read_image_ray_depth(tmp_path, 99)
    t_e, ok_e = z_depth_to_ray_distance(dm_e.values, rg_e, direction_z_eps=1e-6)
    expected_ok = np.array([[False, False, False], [False, True, True]])
    np.testing.assert_array_equal(ok_e, expected_ok)
    assert t_e[1, 1] == pytest.approx(4.0)
    assert t_e[1, 2] == pytest.approx(4.0)

    xyz_e, ok_xyz = lift_depth_to_local_xyz(dm_e, rg_e, direction_z_eps=1e-6)
    np.testing.assert_array_equal(ok_xyz, expected_ok)
    assert xyz_e[1, 1, 2] == pytest.approx(2.5)
    assert xyz_e[1, 2, 2] == pytest.approx(-1.5)

    # ray_distance_to_z_depth inverse check
    z_back, ok_back = ray_distance_to_z_depth(t_e, rg_e, valid_mask=ok_e)
    np.testing.assert_array_equal(ok_back, expected_ok)
    np.testing.assert_allclose(z_back[ok_back], z2[ok_back], atol=1e-12)


def test_pi4_conversion_offaxis_boundary_invalid_per_frame_noncentral_scale_pose(tmp_path):
    """End-to-end test of Pi4 local XYZ conversion and integer-grid-then-bilinear motion lifting."""
    h, w = 10, 12
    base = _write_minimal_base_model(tmp_path, width=w, height=h)
    dom = PixelDomain.identity(w, h, pixel_convention="integer_center")
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))

    # Frame 1 (central, wide off-axis rays + depth jump + invalid pixels + confidence)
    rx1 = (u - 5.5) / 4.0 + 0.05 * ((u - 5.5) / 4.0) ** 3
    ry1 = (v - 4.5) / 4.0
    z1 = 1.2 + 0.25 * u + np.where(u >= 6, 3.0, 0.0)
    xyz1 = np.stack([rx1 * z1, ry1 * z1, z1], axis=-1)
    xyz1[2, 3] = [0.0, 0.0, -0.5]  # behind camera -> invalid
    xyz1[4, 4] = [np.nan, 1.0, 2.0]  # NaN -> invalid
    xyz1[0, 0] = [0.0, 0.0, 0.0]  # zero -> invalid
    conf1 = np.full((h, w), 0.9, dtype=np.float64)
    conf1[7, 8] = np.nan  # NaN confidence -> invalid

    # Frame 2 (same CAMERA_ID=1, DIFFERENT per-frame rays + non-central origins!)
    rx2 = (u - 6.2) / 5.0 - 0.04 * ((v - 4.0) / 5.0) ** 2
    ry2 = (v - 4.1) / 4.8
    orig2 = np.stack([0.02 * (u - 5.5), -0.015 * (v - 4.5), 0.05 * np.sin(0.3 * u)], axis=-1)
    dz2 = 2.0 + 0.1 * v + 0.15 * u
    xyz2 = np.stack(
        [orig2[..., 0] + dz2 * rx2, orig2[..., 1] + dz2 * ry2, orig2[..., 2] + dz2], axis=-1
    )

    frames = [
        Pi4LocalXyzFrame(1, 1, xyz1, dom, confidence=conf1),
        Pi4LocalXyzFrame(2, 1, xyz2, dom, origins=orig2),
    ]
    manifests = convert_pi4_sequence_local_xyz(
        tmp_path,
        frames,
        ray_encoding="z_normalized",
        dtype="float64",
        length_unit="meter",
        base_model=base,
    )
    assert set(manifests.depth_maps) == {1, 2}
    # Both frames share CAMERA_ID=1 yet have DISTINCT image-scoped derived ray grids!
    assert manifests.depth_maps[1].ray_grid_id != manifests.depth_maps[2].ray_grid_id
    for iid in (1, 2):
        rg_meta = manifests.ray_grids[manifests.depth_maps[iid].ray_grid_id]
        assert rg_meta.binding == RayGridBinding("image", 1, image_id=iid)
        assert rg_meta.provenance == PI4_DERIVED_PROVENANCE
        assert rg_meta.extra["derivation"]["derived"] is True
        assert rg_meta.extra["derivation"]["independent_camera_calibration"] is False

    assert validate_ray_depth(tmp_path, base_model=base, check_arrays=True) == []

    # Check frame 1 invalid mask, boundaries, adjacent-to-invalid exact integer, and bilinear lift
    rg1, dm1 = read_image_ray_depth(tmp_path, 1, base_model=base)
    assert dm1.confidence is not None
    expected_invalid = {(0, 0), (2, 3), (4, 4), (7, 8)}
    for r in range(h):
        for c in range(w):
            assert bool(dm1.valid_mask[r, c]) == ((r, c) not in expected_invalid)

    queries = np.array(
        [
            [5.5, 5.5],  # straddling depth jump (u=5..6)
            [w - 1.0, h - 1.0],  # bottom-right exact corner
            [0.0, h - 1.0],  # bottom-left exact corner
            [w - 1.0, 0.0],  # top-right exact corner
            [3.0, 3.0],  # exact integer adjacent to invalid (row=2, col=3): MUST stay valid!
            [3.2, 2.5],  # interior touching invalid (row=2, col=3): MUST be invalid!
            [-0.01, 5.0],  # out of bounds left
            [w - 0.99, 5.0],  # out of bounds right
            [5.0, h - 0.99],  # out of bounds bottom
        ],
        dtype=np.float64,
    )
    lifted, ok = lift_pixels_local_xyz(dm1, rg1, queries, coord_space="integer_center")
    assert ok.tolist() == [True, True, True, True, True, False, False, False, False]

    # Exact match with reference bilinear on original xyz1
    ref_jump = 0.25 * (xyz1[5, 5] + xyz1[5, 6] + xyz1[6, 5] + xyz1[6, 6])
    np.testing.assert_allclose(lifted[0], ref_jump, atol=1e-12)
    np.testing.assert_allclose(lifted[1], xyz1[h - 1, w - 1], atol=1e-12)
    np.testing.assert_allclose(lifted[4], xyz1[3, 3], atol=1e-12)

    # OpenCV + 0.5 == COLMAP half-pixel query yields identical result
    q_cm = np.stack(opencv_to_colmap_xy(queries[:, 0], queries[:, 1]), axis=-1)
    lifted_cm, ok_cm = lift_pixels_local_xyz(dm1, rg1, q_cm, coord_space="colmap_half_pixel")
    np.testing.assert_array_equal(ok_cm, ok)
    np.testing.assert_allclose(lifted_cm, lifted, atol=1e-12)

    # Frame 2 (non-central origins + non-identity SE(3) pose + scale equivariance)
    rg2, dm2 = read_image_ray_depth(tmp_path, 2, base_model=base)
    assert rg2.meta.origin_mode == "per_pixel"
    q2 = np.array([[2.3, 3.7], [w - 1.5, h - 1.25]], dtype=np.float64)
    l2, ok2 = lift_pixels_local_xyz(dm2, rg2, q2)
    assert np.all(ok2)
    # Compare with reference bilinear on original xyz2
    for i, (x, y) in enumerate(q2):
        u0, v0 = int(np.floor(x)), int(np.floor(y))
        a, b = x - u0, y - v0
        ref = (
            (1 - a) * (1 - b) * xyz2[v0, u0]
            + a * (1 - b) * xyz2[v0, u0 + 1]
            + (1 - a) * b * xyz2[v0 + 1, u0]
            + a * b * xyz2[v0 + 1, u0 + 1]
        )
        np.testing.assert_allclose(l2[i], ref, atol=1e-12)

    # World SE(3) round-trip: R @ p_world + t == p_cam
    w2, wok2 = lift_pixels_world_xyz(dm2, rg2, base.images[2], q2)
    assert np.all(wok2)
    rot = qvec_to_rotmat(base.images[2].qvec)
    tvec = np.asarray(base.images[2].tvec, dtype=np.float64)
    reproj_cam = w2 @ rot.T + tvec
    np.testing.assert_allclose(reproj_cam, l2, atol=1e-12)

    # Wrong image identity rejected by world lift
    with pytest.raises(ValueError, match="image identity"):
        lift_pixels_world_xyz(dm2, rg2, base.images[1], q2)

    # Uniform scale equivariance (scale=3.7 leaves rays invariant, scales origins & depth & XYZ)
    scale = 3.7
    r_s, d_s, ok_s, o_s = local_xyz_to_ray_depth(
        xyz2 * scale, ray_encoding="z_normalized", origins=orig2 * scale, dtype="float64"
    )
    assert np.all(ok_s)
    np.testing.assert_allclose(r_s, rg2.rays, atol=1e-12)
    np.testing.assert_allclose(d_s, dm2.values * scale, atol=1e-12)
    np.testing.assert_allclose(o_s, rg2.origins * scale, atol=1e-12)

    # World dense lift consistency
    dense_w, dense_ok = lift_depth_to_world_xyz(dm2, rg2, base.images[2])
    assert np.all(dense_ok)
    np.testing.assert_allclose(
        dense_w, local_xyz_to_world_xyz(xyz2, base.images[2].qvec, base.images[2].tvec), atol=1e-12
    )


def test_legacy_reader_hook_converts_cleanly_to_ray_depth(tmp_path):
    """Caller-supplied read-only legacy adapter plugs into ray_grid + depth_map conversion."""
    base = _write_minimal_base_model(tmp_path, width=4, height=3)
    xyz = np.ones((3, 4, 3), dtype=np.float32)
    xyz[..., 2] = 2.5

    def fake_legacy_reader(model_dir: Path, image_id: int):
        assert model_dir == tmp_path
        return LegacyPointMapView(image_id=image_id, local_xyz=xyz, source_path=model_dir / "old")

    view = read_legacy_point_map(tmp_path, 1, reader=fake_legacy_reader)
    assert view.image_id == 1
    dom = PixelDomain.identity(4, 3)
    rg_meta, dm_meta = convert_pi4_frame_local_xyz(
        tmp_path,
        Pi4LocalXyzFrame(
            image_id=view.image_id,
            camera_id=1,
            local_xyz=view.local_xyz,
            pixel_domain=dom,
            valid_mask=view.valid_mask,
        ),
        base_model=base,
    )
    assert rg_meta.ray_encoding == "z_normalized"
    assert dm_meta.depth_kind == "z_depth"
    rg, dm = read_image_ray_depth(tmp_path, 1, base_model=base)
    out_xyz, out_ok = lift_depth_to_local_xyz(dm, rg)
    assert np.all(out_ok)
    np.testing.assert_allclose(out_xyz, xyz, atol=1e-6)


def test_cropped_resized_source_coord_space_lifting(tmp_path):
    base = _write_minimal_base_model(tmp_path, width=20, height=16)
    dom = PixelDomain.cropped_and_resized(
        4, 4, 20, 16, crop_x=4.0, crop_y=2.0, crop_w=8.0, crop_h=8.0
    )
    u, v = np.meshgrid(np.arange(4, dtype=np.float64), np.arange(4, dtype=np.float64))
    xyz = np.stack([u * 0.5, v * 0.5, np.full_like(u, 2.0)], axis=-1)
    convert_pi4_frame_local_xyz(
        tmp_path,
        Pi4LocalXyzFrame(1, 1, xyz, dom),
        dtype="float64",
        base_model=base,
    )
    rg, dm = read_image_ray_depth(tmp_path, 1, base_model=base)
    # Grid index (1.5, 2.5) maps to source COLMAP (4 + 2*(1.5+0.5), 2 + 2*(2.5+0.5)) = (8.0, 8.0)
    src_x, src_y = dom.grid_index_to_source_colmap(1.5, 2.5)
    p_grid, ok_g = lift_pixels_local_xyz(dm, rg, [1.5, 2.5], coord_space="integer_center")
    p_src, ok_s = lift_pixels_local_xyz(dm, rg, [src_x, src_y], coord_space="source_colmap")
    assert ok_g and ok_s
    np.testing.assert_allclose(p_src, p_grid, atol=1e-12)


def test_manifest_header_mismatch_detected(tmp_path):
    base = _write_minimal_base_model(tmp_path, width=4, height=3)
    dom = PixelDomain.identity(4, 3)
    write_ray_grid(
        tmp_path,
        ray_grid_id="cam_1",
        binding=RayGridBinding("camera", 1),
        pixel_domain=dom,
        rays=np.zeros((3, 4, 2), dtype=np.float32),
    )
    write_depth_map(
        tmp_path,
        image_id=1,
        camera_id=1,
        ray_grid_id="cam_1",
        depth_kind="z_depth",
        pixel_domain=dom,
        values=np.full((3, 4), 1.5, dtype=np.float32),
    )
    # Tamper depth_maps.json depth_kind from z_depth to ray_distance without rewriting .c4dep!
    manifest = json.loads((tmp_path / DEPTH_MAPS_JSON).read_text(encoding="utf-8"))
    manifest["depth_maps"]["1"]["depth_kind"] = "ray_distance"
    (tmp_path / DEPTH_MAPS_JSON).write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="depth_kind"):
        read_depth_map(tmp_path, 1, base_model=base)
    probs = validate_ray_depth(tmp_path, base_model=base)
    assert any(p.code == "depth_map.invalid" and "depth_kind" in p.message for p in probs)
    # Also ensure ray_grids.json exists and stays valid
    assert (tmp_path / RAY_GRIDS_JSON).exists()


def test_pi4_example_script_runs_and_meets_error_bounds(tmp_path):
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "pi4_local_xyz_example.py"
    spec = importlib.util.spec_from_file_location("pi4_local_xyz_example", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    stats = mod.run_demo(tmp_path)

    zn = stats["z_normalized+z_depth"]
    ux = stats["unit_xyz+ray_distance"]
    assert zn["dense_float_bytes_per_px"] == pytest.approx(12.0)
    assert ux["dense_float_bytes_per_px"] == pytest.approx(16.0)
    assert zn["dense_max_abs_err_m"] < 1e-5
    assert zn["subpix_max_abs_err_m"] < 1e-5
    assert ux["dense_max_abs_err_m"] < 1e-5
    assert ux["subpix_max_abs_err_m"] < 1e-5
    # Naive separate ray+depth interpolation has large measurable error (>1cm here)
    assert zn["naive_separate_interp_max_err_m"] > 1e-2
    assert ux["naive_separate_interp_max_err_m"] > 1e-2
