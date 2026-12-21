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
