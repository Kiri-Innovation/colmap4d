"""Convert per-frame π⁴ local XYZ point maps into COLMAP4D ``ray_grid`` + ``depth_map``.

π⁴ empirical contract
---------------------
- π⁴ natively regresses per-image, per-pixel ``(rx, ry, 1)`` rays that vary measurably from
  frame to frame, paired with camera ``+Z`` depth in meters (COLMAP camera-local frame:
  ``+X`` right, ``+Y`` down, ``+Z`` forward).
- Existing per-frame local XYZ outputs ``(X, Y, Z)`` (e.g. a 300-frame capture) can be
  converted without re-running inference via:

      rx = (X - ox) / (Z - oz),   ry = (Y - oy) / (Z - oz),   depth = Z

  (for central cameras ``o = 0``: ``rx = X / Z``, ``ry = Y / Z``, ``depth = Z``).
- Every converted frame receives an **``image``-scoped** ray grid (never implicitly shared by
  ``camera_id``), explicitly marked ``provenance="derived_from_local_xyz"`` with derivation
  and floating-point rounding metadata.
- Invalid masks are always computed and persisted; optional ``confidence`` maps are preserved.
- ``ray_encoding="z_normalized"`` + ``depth_kind="z_depth"`` is the default (12 B/px dense
  float payload at float32, matching raw float32 XYZ before mask/confidence/header metadata;
  no compression is promised). Callers may also opt into ``ray_encoding="unit_xyz"`` +
  ``depth_kind="ray_distance"`` (16 B/px dense float payload at float32).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from colmap4d.colmap_io import BaseModel
from colmap4d.point_map import (
    PointMapMeta,
    PointMapsManifest,
    load_point_maps_manifest,
    normalize_point_map_fields,
    write_unified_point_map,
)
from colmap4d.ray_depth import (
    DepthMapMeta,
    PixelDomain,
    RayDepthManifests,
    RayGridBinding,
    RayGridMeta,
    load_ray_depth_manifests,
    local_xyz_to_ray_depth,
    write_depth_map,
    write_ray_grid,
)

PI4_DERIVED_PROVENANCE = "derived_from_local_xyz"


@dataclass(frozen=True)
class Pi4LocalXyzFrame:
    """One frame of π⁴ camera-local XYZ predictions ready for conversion."""

    image_id: int
    camera_id: int
    local_xyz: Any  # (H, W, 3) camera-local XYZ (+X right, +Y down, +Z forward)
    pixel_domain: PixelDomain
    valid_mask: Any | None = None  # optional (H, W) bool/uint8
    confidence: Any | None = None  # optional (H, W) float
    origins: Any | None = None  # optional (H, W, 3) non-central ray origins
    ray_grid_id: str | None = None
    rgb: Any | None = None  # optional (H, W, 3) uint8 [0, 255] or float32 [0.0, 1.0]
    time_ns: int | None = None  # optional independent int64 ns time center
    time_source: str | None = None  # "explicit" | "inherit_image" | "none"
    clock_domain: str | None = None
    time_convention: str | None = None


def _derivation_metadata(
    *, ray_encoding: str, depth_kind: str, dtype: str, has_origins: bool
) -> dict[str, Any]:
    if ray_encoding == "z_normalized":
        formula = (
            "rx=(X-ox)/(Z-oz), ry=(Y-oy)/(Z-oz), implicit rz=1"
            if has_origins
            else "rx=X/Z, ry=Y/Z, implicit rz=1"
        )
    else:
        formula = "d=(p-o)/||p-o||_2, t=||p-o||_2" if has_origins else "d=p/||p||_2, t=||p||_2"
    return {
        "derived": True,
        "source": "pi4_local_xyz",
        "independent_camera_calibration": False,
        "per_frame_unique": True,
        "ray_encoding": ray_encoding,
        "depth_kind": depth_kind,
        "formula": formula,
        "float_error_note": (
            f"Derived from local XYZ in float64 intermediate precision then cast to {dtype}; "
            "introduces O(eps_dtype) rounding error relative to raw local_xyz and is NOT an "
            "independent geometric camera calibration."
        ),
    }


def convert_pi4_frame_local_xyz(
    model_dir: str | Path,
    frame: Pi4LocalXyzFrame,
    *,
    ray_encoding: str = "z_normalized",
    depth_kind: str | None = None,
    min_z: float = 0.0,
    min_range: float = 1e-6,
    dtype: str = "float32",
    length_unit: str = "meter",
    base_model: BaseModel | None = None,
    extra: Mapping[str, Any] | None = None,
) -> tuple[RayGridMeta, DepthMapMeta]:
    """Convert one π⁴ local-XYZ frame into an ``image``-scoped ray grid + depth map.

    Never shares a ray grid across frames by ``camera_id`` and never emits XYZ ``point_maps``.
    """
    resolved_depth_kind = (
        ("z_depth" if ray_encoding == "z_normalized" else "ray_distance")
        if depth_kind is None
        else depth_kind
    )
    if base_model is not None:
        img = base_model.images.get(frame.image_id)
        if img is None:
            raise ValueError(f"IMAGE_ID {frame.image_id} not found in base_model")
        if img.camera_id != frame.camera_id:
            raise ValueError(
                f"frame camera_id {frame.camera_id} != model image {img.id} "
                f"camera_id {img.camera_id}"
            )
        cam = base_model.cameras.get(frame.camera_id)
        if cam is None:
            raise ValueError(f"CAMERA_ID {frame.camera_id} not found in base_model")
        if (
            frame.pixel_domain.source_width != cam.width
            or frame.pixel_domain.source_height != cam.height
        ):
            raise ValueError(
                f"pixel_domain source ({frame.pixel_domain.source_width}x"
                f"{frame.pixel_domain.source_height}) != camera {cam.id} ({cam.width}x{cam.height})"
            )

    rays, depth_vals, valid_mask, origins_out = local_xyz_to_ray_depth(
        frame.local_xyz,
        ray_encoding=ray_encoding,
        depth_kind=resolved_depth_kind,
        valid_mask=frame.valid_mask,
        origins=frame.origins,
        require_positive_z=True,
        min_z=min_z,
        min_range=min_range,
        dtype=dtype,
    )

    rg_id = frame.ray_grid_id or f"pi4_image_{frame.image_id}"
    binding = RayGridBinding(
        scope="image",
        camera_id=frame.camera_id,
        image_id=frame.image_id,
    )
    derivation = _derivation_metadata(
        ray_encoding=ray_encoding,
        depth_kind=resolved_depth_kind,
        dtype=dtype,
        has_origins=origins_out is not None,
    )
    ray_extra = dict(extra) if extra else {}
    ray_extra["derivation"] = derivation
    dep_extra = dict(extra) if extra else {}
    dep_extra["derivation"] = derivation

    # Clean invalid confidence pixels to 0.0 if caller provided confidence.
    conf_clean = None
    if frame.confidence is not None:
        import numpy as np

        conf_arr = np.asarray(frame.confidence, dtype=np.float64)
        if conf_arr.shape != depth_vals.shape:
            raise ValueError(f"confidence shape {conf_arr.shape} != {depth_vals.shape}")
        # Non-finite confidence on a valid pixel also invalidates that pixel.
        finite_conf = np.isfinite(conf_arr)
        valid_mask = valid_mask & finite_conf
        rays[~valid_mask] = 0.0
        depth_vals[~valid_mask] = 0.0
        if origins_out is not None:
            origins_out[~valid_mask] = 0.0
        conf_clean = np.zeros_like(depth_vals)
        conf_clean[valid_mask] = conf_arr[valid_mask].astype(depth_vals.dtype)

    ray_meta = write_ray_grid(
        model_dir,
        ray_grid_id=rg_id,
        binding=binding,
        pixel_domain=frame.pixel_domain,
        rays=rays,
        ray_encoding=ray_encoding,
        origins=origins_out,
        valid_mask=valid_mask,
        dtype=dtype,
        provenance=PI4_DERIVED_PROVENANCE,
        length_unit=length_unit,
        extra=ray_extra,
    )
    dep_meta = write_depth_map(
        model_dir,
        image_id=frame.image_id,
        camera_id=frame.camera_id,
        ray_grid_id=rg_id,
        depth_kind=resolved_depth_kind,
        pixel_domain=frame.pixel_domain,
        values=depth_vals,
        valid_mask=valid_mask,
        confidence=conf_clean,
        dtype=dtype,
        provenance=PI4_DERIVED_PROVENANCE,
        length_unit=length_unit,
        extra=dep_extra,
        check_ray_grid=True,
    )
    return ray_meta, dep_meta


def convert_pi4_sequence_local_xyz(
    model_dir: str | Path,
    frames: Iterable[Pi4LocalXyzFrame],
    *,
    ray_encoding: str = "z_normalized",
    depth_kind: str | None = None,
    min_z: float = 0.0,
    min_range: float = 1e-6,
    dtype: str = "float32",
    length_unit: str = "meter",
    base_model: BaseModel | None = None,
) -> RayDepthManifests:
    """Convert a sequence of π⁴ local-XYZ frames into per-image ray grids + depth maps."""
    seen_images: set[int] = set()
    for frame in frames:
        if frame.image_id in seen_images:
            raise ValueError(f"duplicate image_id {frame.image_id} in π⁴ frame sequence")
        seen_images.add(frame.image_id)
        convert_pi4_frame_local_xyz(
            model_dir,
            frame,
            ray_encoding=ray_encoding,
            depth_kind=depth_kind,
            min_z=min_z,
            min_range=min_range,
            dtype=dtype,
            length_unit=length_unit,
            base_model=base_model,
        )
    return load_ray_depth_manifests(model_dir)


def convert_pi4_frame_to_point_map(
    model_dir: str | Path,
    frame: Pi4LocalXyzFrame,
    *,
    fields: str | tuple[str, ...] = ("D",),
    ray_encoding: str = "z_normalized",
    min_z: float = 0.0,
    min_range: float = 1e-6,
    dtype: str = "float32",
    color_dtype: str | None = None,
    color_space: str | None = None,
    xyz_depth_consistency: str | None = None,
    meters_per_unit: float | None = 1.0,
    length_unit: str = "meter",
    base_model: BaseModel | None = None,
    extra: Mapping[str, Any] | None = None,
) -> tuple[RayGridMeta | None, PointMapMeta]:
    """Convert one π⁴ local-XYZ frame into unified ``point_map`` (+ ``ray_grid`` when ``D``-only).

    Never emits standalone ``depth_maps.json`` / ``.c4dep`` files.
    - When ``fields`` includes ``D`` without ``XYZ`` (e.g. ``D`` or ``RGBD``), writes an
      image-scoped ``.c4ray`` (``z_normalized`` or ``unit_xyz``) and a unified ``.c4pm``
      explicitly referencing ``ray_grid_id`` with ``depth_kind="z_depth"``.
    - When ``fields`` is ``XYZ`` or ``XYZRGB``, writes ONLY the unified ``.c4pm`` (no ``ray_grid``).
    - When ``fields`` includes both ``XYZ`` and ``D`` (``XYZD`` / ``XYZRGBD``), writes the
      unified ``.c4pm`` (validating ``xyz_depth_consistency``) and, if ``xyz_depth_consistency``
      is ``"prefer_depth"``, also writes the per-image ``ray_grid``.
    """
    import numpy as np

    norm_fields = normalize_point_map_fields(fields)
    has_xyz = "X" in norm_fields
    has_rgb = "R" in norm_fields
    has_depth = "D" in norm_fields
    if has_rgb and frame.rgb is None:
        raise ValueError(f"fields={norm_fields} includes RGB but frame.rgb is None")

    if base_model is not None:
        img = base_model.images.get(frame.image_id)
        if img is None:
            raise ValueError(f"IMAGE_ID {frame.image_id} not found in base_model")
        if img.camera_id != frame.camera_id:
            raise ValueError(
                f"frame camera_id {frame.camera_id} != model image {img.id} "
                f"camera_id {img.camera_id}"
            )
        cam = base_model.cameras.get(frame.camera_id)
        if cam is None:
            raise ValueError(f"CAMERA_ID {frame.camera_id} not found in base_model")
        if (
            frame.pixel_domain.source_width != cam.width
            or frame.pixel_domain.source_height != cam.height
        ):
            raise ValueError(
                f"pixel_domain source ({frame.pixel_domain.source_width}x"
                f"{frame.pixel_domain.source_height}) != camera {cam.id} ({cam.width}x{cam.height})"
            )

    need_ray_grid = has_depth and (not has_xyz or xyz_depth_consistency == "prefer_depth")
    ray_meta: RayGridMeta | None = None
    rg_id: str | None = None
    np_dt = np.dtype("<f4" if dtype == "float32" else "<f8")

    if need_ray_grid:
        rays, depth_vals, valid_mask, origins_out = local_xyz_to_ray_depth(
            frame.local_xyz,
            ray_encoding=ray_encoding,
            depth_kind="z_depth",
            valid_mask=frame.valid_mask,
            origins=frame.origins,
            require_positive_z=True,
            min_z=min_z,
            min_range=min_range,
            dtype=dtype,
        )
        rg_id = frame.ray_grid_id or f"pi4_image_{frame.image_id}"
        binding = RayGridBinding(
            scope="image",
            camera_id=frame.camera_id,
            image_id=frame.image_id,
        )
        derivation = _derivation_metadata(
            ray_encoding=ray_encoding,
            depth_kind="z_depth",
            dtype=dtype,
            has_origins=origins_out is not None,
        )
        ray_extra = dict(extra) if extra else {}
        ray_extra["derivation"] = derivation
        pm_extra = dict(extra) if extra else {}
        pm_extra["derivation"] = derivation
    else:
        xyz_raw = np.asarray(frame.local_xyz, dtype=np.float64)
        valid_mask = np.all(np.isfinite(xyz_raw), axis=-1)
        if frame.valid_mask is not None:
            valid_mask &= np.asarray(frame.valid_mask, dtype=bool)
        if has_depth:
            valid_mask &= xyz_raw[..., 2] > min_z
        depth_vals = np.zeros(xyz_raw.shape[:2], dtype=np_dt)
        if has_depth:
            depth_vals[valid_mask] = xyz_raw[valid_mask, 2].astype(np_dt)
        rays = origins_out = None
        pm_extra = dict(extra) if extra else {}

    conf_clean = None
    if frame.confidence is not None:
        conf_arr = np.asarray(frame.confidence, dtype=np.float64)
        if conf_arr.shape != valid_mask.shape:
            raise ValueError(f"confidence shape {conf_arr.shape} != {valid_mask.shape}")
        finite_conf = np.isfinite(conf_arr)
        valid_mask = valid_mask & finite_conf
        if rays is not None:
            rays[~valid_mask] = 0.0
        if has_depth:
            depth_vals[~valid_mask] = 0.0
        if origins_out is not None:
            origins_out[~valid_mask] = 0.0
        conf_clean = np.zeros(valid_mask.shape, dtype=np_dt)
        conf_clean[valid_mask] = conf_arr[valid_mask].astype(np_dt)

    if need_ray_grid:
        assert rg_id is not None and rays is not None
        ray_meta = write_ray_grid(
            model_dir,
            ray_grid_id=rg_id,
            binding=binding,
            pixel_domain=frame.pixel_domain,
            rays=rays,
            ray_encoding=ray_encoding,
            origins=origins_out,
            valid_mask=valid_mask,
            dtype=dtype,
            provenance=PI4_DERIVED_PROVENANCE,
            length_unit=length_unit,
            extra=ray_extra,
        )

    xyz_out = None
    if has_xyz:
        xyz_f64 = np.asarray(frame.local_xyz, dtype=np.float64)
        xyz_out = np.zeros(xyz_f64.shape, dtype=np_dt)
        xyz_out[valid_mask] = xyz_f64[valid_mask].astype(np_dt)

    pm_meta = write_unified_point_map(
        model_dir,
        image_id=frame.image_id,
        camera_id=frame.camera_id,
        ray_grid_id=rg_id,
        pixel_domain=frame.pixel_domain,
        fields=norm_fields,
        xyz=xyz_out,
        rgb=frame.rgb if has_rgb else None,
        depth=depth_vals if has_depth else None,
        valid_mask=valid_mask,
        confidence=conf_clean,
        dtype=dtype,
        color_dtype=color_dtype,
        color_space=color_space,
        depth_kind="z_depth" if has_depth else None,
        xyz_depth_consistency=xyz_depth_consistency,
        meters_per_unit=meters_per_unit,
        length_unit=length_unit,
        time_ns=frame.time_ns,
        time_source=frame.time_source,
        clock_domain=frame.clock_domain,
        time_convention=frame.time_convention,
        provenance=PI4_DERIVED_PROVENANCE if need_ray_grid else "pi4_local_xyz",
        extra=pm_extra,
        check_ray_grid=need_ray_grid,
    )
    return ray_meta, pm_meta


def convert_pi4_sequence_to_point_map(
    model_dir: str | Path,
    frames: Iterable[Pi4LocalXyzFrame],
    *,
    fields: str | tuple[str, ...] = ("D",),
    ray_encoding: str = "z_normalized",
    min_z: float = 0.0,
    min_range: float = 1e-6,
    dtype: str = "float32",
    color_dtype: str | None = None,
    color_space: str | None = None,
    xyz_depth_consistency: str | None = None,
    meters_per_unit: float | None = 1.0,
    length_unit: str = "meter",
    base_model: BaseModel | None = None,
) -> PointMapsManifest:
    """Convert a sequence of π⁴ local-XYZ frames into unified ``point_maps.json`` + ``.c4pm``."""
    seen_images: set[int] = set()
    for frame in frames:
        if frame.image_id in seen_images:
            raise ValueError(f"duplicate image_id {frame.image_id} in π⁴ frame sequence")
        seen_images.add(frame.image_id)
        convert_pi4_frame_to_point_map(
            model_dir,
            frame,
            fields=fields,
            ray_encoding=ray_encoding,
            min_z=min_z,
            min_range=min_range,
            dtype=dtype,
            color_dtype=color_dtype,
            color_space=color_space,
            xyz_depth_consistency=xyz_depth_consistency,
            meters_per_unit=meters_per_unit,
            length_unit=length_unit,
            base_model=base_model,
        )
    return load_point_maps_manifest(model_dir, include_legacy=False)
