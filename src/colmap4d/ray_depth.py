"""Additive ``ray_grid`` + ``depth_map`` extension for colmap4d (spec v1).

This module implements per-camera / per-image ray grids (``.c4ray`` + ``ray_grids.json``)
and per-image depth maps (``.c4dep`` + ``depth_maps.json``) without modifying any frozen
colmap4d v1.0 rule or standard COLMAP file.

Dependency boundary
-------------------
- **Zero-dependency core** (stdlib only): manifests, binary headers, path/input guards,
  identity and pixel-domain validation, coordinate-domain helpers, and legacy ``point_map``
  gap detection.
- **Optional ``colmap4d[arrays]``** (``numpy>=1.23``): binary array encode/decode,
  depth/range conversion, on-demand local/world XYZ lifting, integer-grid-then-bilinear
  sub-pixel lifting, and local-XYZ decomposition.

Legacy experimental XYZ ``point_map`` policy
--------------------------------------------
The SDK emits **no** XYZ ``point_map`` / ``point_maps`` files. An exhaustive read-only
audit of ``Kiri-Innovation/colmap4d`` and adjacent repositories found no pre-existing
experimental ``point_maps`` exporter, schema, or on-disk sample. Per the no-guessing rule,
:func:`read_legacy_point_map` raises :class:`LegacyPointMapLayoutUnavailableError` unless
the caller supplies an explicit read-only ``reader`` adapter matching their real legacy
artifact layout.
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
import tempfile
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from colmap4d.colmap_io import BaseModel, Image
from colmap4d.validate import ERROR, WARNING, Problem

# --------------------------------------------------------------------------- #
# constants & binary framing
# --------------------------------------------------------------------------- #
RAY_GRIDS_JSON = "ray_grids.json"
DEPTH_MAPS_JSON = "depth_maps.json"
RAY_GRIDS_EXT_NAME = "colmap4d.ray_grid"
DEPTH_MAPS_EXT_NAME = "colmap4d.depth_map"

RAY_GRID_MAGIC = b"C4DRAY\x00\x00"
DEPTH_MAP_MAGIC = b"C4DDEP\x00\x00"
RAY_GRID_FORMAT_VERSION = 1
DEPTH_MAP_FORMAT_VERSION = 1

COORDINATE_FRAME = "colmap_camera_local"
COORDINATE_AXES = "+X right, +Y down, +Z forward"
DEFAULT_LENGTH_UNIT = "colmap_scene"
DEFAULT_DIRECTION_Z_EPS = 1e-6

PIXEL_CONVENTIONS = ("integer_center", "colmap_half_pixel")
RAY_ENCODINGS = ("z_normalized", "unit_xyz")
DEPTH_KINDS = ("z_depth", "ray_distance")
ORIGIN_MODES = ("zero", "per_pixel")
RAY_SCOPES = ("camera", "image")
SUPPORTED_DTYPES = ("float32", "float64")

_HEADER_STRUCT = struct.Struct("<8sHHBBHIIII")  # 32 bytes, little-endian

# Ray grid flags
_RAY_FLAG_HAS_ORIGINS = 0x0001
_RAY_FLAG_HAS_VALID_MASK = 0x0002
_RAY_FLAG_IMAGE_SCOPE = 0x0004
_RAY_FLAGS_KNOWN = _RAY_FLAG_HAS_ORIGINS | _RAY_FLAG_HAS_VALID_MASK | _RAY_FLAG_IMAGE_SCOPE

# Depth map flags
_DEPTH_FLAG_HAS_VALID_MASK = 0x0001
_DEPTH_FLAG_HAS_CONFIDENCE = 0x0002
_DEPTH_FLAGS_KNOWN = _DEPTH_FLAG_HAS_VALID_MASK | _DEPTH_FLAG_HAS_CONFIDENCE

_DTYPE_TO_CODE = {"float32": 1, "float64": 2}
_CODE_TO_DTYPE = {1: "float32", 2: "float64"}
_DTYPE_ELEM_SIZE = {"float32": 4, "float64": 8}
_DTYPE_LE_STR = {"float32": "<f4", "float64": "<f8"}
_UNIT_NORM_TOL = {"float32": 1e-4, "float64": 1e-7}

_RAY_ENC_TO_CODE = {"z_normalized": 1, "unit_xyz": 2}
_CODE_TO_RAY_ENC = {1: "z_normalized", 2: "unit_xyz"}
_RAY_ENC_CHANNELS = {"z_normalized": 2, "unit_xyz": 3}

_DEPTH_KIND_TO_CODE = {"z_depth": 1, "ray_distance": 2}
_CODE_TO_DEPTH_KIND = {1: "z_depth", 2: "ray_distance"}

_RAY_GRID_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_UINT32_MAX = 0xFFFFFFFF

LEGACY_POINT_MAP_GAP_REASON = (
    "No authoritative pre-existing experimental COLMAP4D/Pi4 point_maps exporter, schema, "
    "or on-disk sample was found in this repository or adjacent local projects; the SDK "
    "refuses to guess a binary/JSON layout. Supply an explicit read-only `reader` callable "
    "to read_legacy_point_map() once a real legacy layout is available."
)


class LegacyPointMapLayoutUnavailableError(NotImplementedError):
    """Raised when legacy XYZ point_map reading is requested without a verified layout reader."""


def _require_numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "Array I/O and geometry operations in colmap4d.ray_depth require NumPy. "
            "Install it with:  pip install 'colmap4d[arrays]'"
        ) from exc
    return np


# --------------------------------------------------------------------------- #
# strict input & path guards (zero-dep)
# --------------------------------------------------------------------------- #
def _check_uint32(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0 or value > _UINT32_MAX:
        raise ValueError(f"{name} must be in [0, {_UINT32_MAX}], got {value}")
    return value


def _check_positive_u32(value: Any, name: str) -> int:
    val = _check_uint32(value, name)
    if val <= 0:
        raise ValueError(f"{name} must be > 0, got {val}")
    return val


def _check_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _validate_ray_grid_id(ray_grid_id: Any) -> str:
    if not isinstance(ray_grid_id, str) or not _RAY_GRID_ID_RE.match(ray_grid_id):
        raise ValueError(
            f"invalid ray_grid_id {ray_grid_id!r}: must match {_RAY_GRID_ID_RE.pattern}"
        )
    if ray_grid_id in {".", ".."}:
        raise ValueError(f"invalid ray_grid_id {ray_grid_id!r}")
    return ray_grid_id


def _validate_relpath(relpath: Any) -> str:
    if not isinstance(relpath, str) or not relpath:
        raise ValueError(f"path must be a non-empty relative POSIX string, got {relpath!r}")
    if "\x00" in relpath or "\\" in relpath or relpath.startswith("/") or ":" in relpath:
        raise ValueError(f"unsafe relative path {relpath!r}")
    parts = relpath.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"unsafe relative path segments in {relpath!r}")
    return relpath


def _resolve_safe_path(model_dir: str | Path, relpath: str, *, for_write: bool = False) -> Path:
    """Resolve ``relpath`` strictly inside ``model_dir``, blocking traversal & symlink escapes."""
    clean = _validate_relpath(relpath)
    root = Path(model_dir).resolve()
    candidate = root.joinpath(*clean.split("/"))
    # Reject symlinks anywhere along the relative subpath that escape model_dir.
    cur = root
    for part in clean.split("/"):
        cur = cur / part
        if os.path.islink(cur):
            target = cur.resolve()
            if not _is_within(target, root):
                raise ValueError(f"symlink {relpath!r} escapes model directory {root}")
    resolved = candidate.resolve()
    if not _is_within(resolved, root) or resolved == root:
        raise ValueError(f"path {relpath!r} escapes model directory {root}")
    if for_write and resolved.is_dir():
        raise ValueError(f"target path {relpath!r} is a directory")
    return resolved


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _align8_pad(byte_len: int) -> int:
    return (-byte_len) % 8


# --------------------------------------------------------------------------- #
# OpenCV <-> COLMAP half-pixel helpers (zero-dep, work on scalars & arrays)
# --------------------------------------------------------------------------- #
def opencv_to_colmap_xy(x: Any, y: Any) -> tuple[Any, Any]:
    """Convert OpenCV integer-center pixel coordinates ``(u, v)`` to COLMAP ``(u+0.5, v+0.5)``."""
    return x + 0.5, y + 0.5


def colmap_to_opencv_xy(x: Any, y: Any) -> tuple[Any, Any]:
    """Convert COLMAP half-pixel coordinates ``(x_c, y_c)`` to OpenCV integer-center ``(u, v)``."""
    return x - 0.5, y - 0.5


# --------------------------------------------------------------------------- #
# data models (zero-dep)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PixelMapping:
    """Affine map from grid pixel index ``(u, v)`` to source COLMAP half-pixel coordinates:

    ``x_src_colmap = scale_x * (u + 0.5) + offset_x``
    ``y_src_colmap = scale_y * (v + 0.5) + offset_y``
    """

    scale_x: float = 1.0
    scale_y: float = 1.0
    offset_x: float = 0.0
    offset_y: float = 0.0

    def __post_init__(self) -> None:
        sx = _check_finite_float(self.scale_x, "mapping_to_source.scale_x")
        sy = _check_finite_float(self.scale_y, "mapping_to_source.scale_y")
        ox = _check_finite_float(self.offset_x, "mapping_to_source.offset_x")
        oy = _check_finite_float(self.offset_y, "mapping_to_source.offset_y")
        if sx <= 0.0 or sy <= 0.0:
            raise ValueError(f"mapping scales must be > 0, got ({sx}, {sy})")
        object.__setattr__(self, "scale_x", sx)
        object.__setattr__(self, "scale_y", sy)
        object.__setattr__(self, "offset_x", ox)
        object.__setattr__(self, "offset_y", oy)

    def matches(self, other: PixelMapping, *, tol: float = 1e-9) -> bool:
        return (
            abs(self.scale_x - other.scale_x) <= tol
            and abs(self.scale_y - other.scale_y) <= tol
            and abs(self.offset_x - other.offset_x) <= tol
            and abs(self.offset_y - other.offset_y) <= tol
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "scale_x": self.scale_x,
            "scale_y": self.scale_y,
            "offset_x": self.offset_x,
            "offset_y": self.offset_y,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PixelMapping:
        if not isinstance(data, Mapping):
            raise ValueError("mapping_to_source must be a JSON object")
        for key in ("scale_x", "scale_y", "offset_x", "offset_y"):
            if key not in data:
                raise ValueError(f"mapping_to_source missing required key {key!r}")
        return cls(
            scale_x=data["scale_x"],
            scale_y=data["scale_y"],
            offset_x=data["offset_x"],
            offset_y=data["offset_y"],
        )


@dataclass(frozen=True)
class PixelDomain:
    """Explicit pixel grid dimensions, convention, and affine mapping to the COLMAP source image."""

    width: int
    height: int
    source_width: int
    source_height: int
    pixel_convention: str = "integer_center"
    mapping_to_source: PixelMapping = field(default_factory=PixelMapping)
    domain_id: str | None = None

    def __post_init__(self) -> None:
        w = _check_positive_u32(self.width, "pixel_domain.width")
        h = _check_positive_u32(self.height, "pixel_domain.height")
        sw = _check_positive_u32(self.source_width, "pixel_domain.source_width")
        sh = _check_positive_u32(self.source_height, "pixel_domain.source_height")
        if self.pixel_convention not in PIXEL_CONVENTIONS:
            raise ValueError(
                f"pixel_convention must be one of {PIXEL_CONVENTIONS}, "
                f"got {self.pixel_convention!r}"
            )
        if not isinstance(self.mapping_to_source, PixelMapping):
            raise ValueError("mapping_to_source must be a PixelMapping instance")
        if self.domain_id is not None and (
            not isinstance(self.domain_id, str) or not self.domain_id
        ):
            raise ValueError("domain_id must be a non-empty string or None")
        object.__setattr__(self, "width", w)
        object.__setattr__(self, "height", h)
        object.__setattr__(self, "source_width", sw)
        object.__setattr__(self, "source_height", sh)

    @classmethod
    def identity(
        cls,
        width: int,
        height: int,
        *,
        pixel_convention: str = "integer_center",
        domain_id: str | None = None,
    ) -> PixelDomain:
        return cls(
            width=width,
            height=height,
            source_width=width,
            source_height=height,
            pixel_convention=pixel_convention,
            mapping_to_source=PixelMapping(1.0, 1.0, 0.0, 0.0),
            domain_id=domain_id,
        )

    @classmethod
    def resized(
        cls,
        width: int,
        height: int,
        source_width: int,
        source_height: int,
        *,
        pixel_convention: str = "integer_center",
        align_corners: bool = False,
        domain_id: str | None = None,
    ) -> PixelDomain:
        w = _check_positive_u32(width, "width")
        h = _check_positive_u32(height, "height")
        sw = _check_positive_u32(source_width, "source_width")
        sh = _check_positive_u32(source_height, "source_height")
        if align_corners:
            if w < 2 or h < 2 or sw < 2 or sh < 2:
                raise ValueError("align_corners=True requires width,height,source >= 2")
            sx = (sw - 1) / (w - 1)
            sy = (sh - 1) / (h - 1)
            ox = 0.5 * (1.0 - sx)
            oy = 0.5 * (1.0 - sy)
        else:
            sx = sw / w
            sy = sh / h
            ox = 0.0
            oy = 0.0
        return cls(
            width=w,
            height=h,
            source_width=sw,
            source_height=sh,
            pixel_convention=pixel_convention,
            mapping_to_source=PixelMapping(sx, sy, ox, oy),
            domain_id=domain_id,
        )

    @classmethod
    def cropped_and_resized(
        cls,
        width: int,
        height: int,
        source_width: int,
        source_height: int,
        *,
        crop_x: float,
        crop_y: float,
        crop_w: float,
        crop_h: float,
        pixel_convention: str = "integer_center",
        domain_id: str | None = None,
    ) -> PixelDomain:
        w = _check_positive_u32(width, "width")
        h = _check_positive_u32(height, "height")
        cx = _check_finite_float(crop_x, "crop_x")
        cy = _check_finite_float(crop_y, "crop_y")
        cw = _check_finite_float(crop_w, "crop_w")
        ch = _check_finite_float(crop_h, "crop_h")
        if cw <= 0.0 or ch <= 0.0:
            raise ValueError(f"crop_w and crop_h must be > 0, got ({cw}, {ch})")
        return cls(
            width=w,
            height=h,
            source_width=source_width,
            source_height=source_height,
            pixel_convention=pixel_convention,
            mapping_to_source=PixelMapping(cw / w, ch / h, cx, cy),
            domain_id=domain_id,
        )

    def matches(self, other: PixelDomain, *, tol: float = 1e-9) -> bool:
        return (
            self.width == other.width
            and self.height == other.height
            and self.source_width == other.source_width
            and self.source_height == other.source_height
            and self.pixel_convention == other.pixel_convention
            and self.domain_id == other.domain_id
            and self.mapping_to_source.matches(other.mapping_to_source, tol=tol)
        )

    def grid_index_to_colmap(self, u: Any, v: Any) -> tuple[Any, Any]:
        return opencv_to_colmap_xy(u, v)

    def colmap_to_grid_index(self, x_colmap: Any, y_colmap: Any) -> tuple[Any, Any]:
        return colmap_to_opencv_xy(x_colmap, y_colmap)

    def grid_index_to_source_colmap(self, u: Any, v: Any) -> tuple[Any, Any]:
        m = self.mapping_to_source
        return m.scale_x * (u + 0.5) + m.offset_x, m.scale_y * (v + 0.5) + m.offset_y

    def source_colmap_to_grid_index(self, x_src: Any, y_src: Any) -> tuple[Any, Any]:
        m = self.mapping_to_source
        return (x_src - m.offset_x) / m.scale_x - 0.5, (y_src - m.offset_y) / m.scale_y - 0.5

    def query_to_grid_index(
        self, x: Any, y: Any, *, coord_space: str | None = None
    ) -> tuple[Any, Any]:
        space = self.pixel_convention if coord_space is None else coord_space
        if space == "integer_center":
            return x, y
        if space == "colmap_half_pixel":
            return colmap_to_opencv_xy(x, y)
        if space == "source_colmap":
            return self.source_colmap_to_grid_index(x, y)
        if space == "source_integer_center":
            sx, sy = opencv_to_colmap_xy(x, y)
            return self.source_colmap_to_grid_index(sx, sy)
        raise ValueError(
            "coord_space must be one of ('integer_center', 'colmap_half_pixel', "
            f"'source_colmap', 'source_integer_center'), got {space!r}"
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "width": self.width,
            "height": self.height,
            "source_width": self.source_width,
            "source_height": self.source_height,
            "pixel_convention": self.pixel_convention,
            "mapping_to_source": self.mapping_to_source.to_dict(),
        }
        if self.domain_id is not None:
            out["domain_id"] = self.domain_id
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PixelDomain:
        if not isinstance(data, Mapping):
            raise ValueError("pixel_domain must be a JSON object")
        for key in (
            "width",
            "height",
            "source_width",
            "source_height",
            "pixel_convention",
            "mapping_to_source",
        ):
            if key not in data:
                raise ValueError(f"pixel_domain missing required key {key!r}")
        return cls(
            width=data["width"],
            height=data["height"],
            source_width=data["source_width"],
            source_height=data["source_height"],
            pixel_convention=data["pixel_convention"],
            mapping_to_source=PixelMapping.from_dict(data["mapping_to_source"]),
            domain_id=data.get("domain_id"),
        )


@dataclass(frozen=True)
class RayGridBinding:
    """Explicit scope binding a ray grid to either a shared ``CAMERA_ID`` or one ``IMAGE_ID``."""

    scope: str  # "camera" | "image"
    camera_id: int
    image_id: int | None = None

    def __post_init__(self) -> None:
        if self.scope not in RAY_SCOPES:
            raise ValueError(f"binding.scope must be one of {RAY_SCOPES}, got {self.scope!r}")
        cid = _check_uint32(self.camera_id, "binding.camera_id")
        object.__setattr__(self, "camera_id", cid)
        if self.scope == "camera":
            if self.image_id is not None:
                raise ValueError("camera-scoped ray grid binding MUST NOT set image_id")
        else:
            if self.image_id is None:
                raise ValueError("image-scoped ray grid binding MUST set image_id")
            iid = _check_uint32(self.image_id, "binding.image_id")
            object.__setattr__(self, "image_id", iid)

    def allows(self, *, image_id: int, camera_id: int) -> bool:
        if self.camera_id != camera_id:
            return False
        if self.scope == "image":
            return self.image_id == image_id
        return True

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"scope": self.scope, "camera_id": self.camera_id}
        if self.scope == "image":
            out["image_id"] = self.image_id
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RayGridBinding:
        if not isinstance(data, Mapping):
            raise ValueError("binding must be a JSON object")
        if "scope" not in data or "camera_id" not in data:
            raise ValueError("binding requires 'scope' and 'camera_id'")
        return cls(scope=data["scope"], camera_id=data["camera_id"], image_id=data.get("image_id"))


@dataclass(frozen=True)
class RayGridMeta:
    ray_grid_id: str
    path: str
    binding: RayGridBinding
    pixel_domain: PixelDomain
    ray_encoding: str  # "z_normalized" | "unit_xyz"
    origin_mode: str  # "zero" | "per_pixel"
    dtype: str  # "float32" | "float64"
    has_valid_mask: bool
    provenance: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_ray_grid_id(self.ray_grid_id)
        _validate_relpath(self.path)
        if not isinstance(self.binding, RayGridBinding):
            raise ValueError("binding must be a RayGridBinding")
        if not isinstance(self.pixel_domain, PixelDomain):
            raise ValueError("pixel_domain must be a PixelDomain")
        if self.ray_encoding not in RAY_ENCODINGS:
            raise ValueError(
                f"ray_encoding must be one of {RAY_ENCODINGS}, got {self.ray_encoding!r}"
            )
        if self.origin_mode not in ORIGIN_MODES:
            raise ValueError(f"origin_mode must be one of {ORIGIN_MODES}, got {self.origin_mode!r}")
        if self.dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"dtype must be one of {SUPPORTED_DTYPES}, got {self.dtype!r}")
        if not isinstance(self.has_valid_mask, bool):
            raise ValueError("has_valid_mask must be a bool")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out.update(
            {
                "ray_grid_id": self.ray_grid_id,
                "path": self.path,
                "binding": self.binding.to_dict(),
                "pixel_domain": self.pixel_domain.to_dict(),
                "ray_encoding": self.ray_encoding,
                "origin_mode": self.origin_mode,
                "dtype": self.dtype,
                "has_valid_mask": self.has_valid_mask,
            }
        )
        if self.provenance is not None:
            out["provenance"] = self.provenance
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RayGridMeta:
        if not isinstance(data, Mapping):
            raise ValueError("ray_grid manifest entry must be a JSON object")
        known = {
            "ray_grid_id",
            "path",
            "binding",
            "pixel_domain",
            "ray_encoding",
            "origin_mode",
            "dtype",
            "has_valid_mask",
            "provenance",
        }
        for req in known - {"provenance"}:
            if req not in data:
                raise ValueError(f"ray_grid entry missing required key {req!r}")
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(
            ray_grid_id=data["ray_grid_id"],
            path=data["path"],
            binding=RayGridBinding.from_dict(data["binding"]),
            pixel_domain=PixelDomain.from_dict(data["pixel_domain"]),
            ray_encoding=data["ray_encoding"],
            origin_mode=data["origin_mode"],
            dtype=data["dtype"],
            has_valid_mask=data["has_valid_mask"],
            provenance=data.get("provenance"),
            extra=extra,
        )


@dataclass(frozen=True)
class DepthMapMeta:
    image_id: int
    camera_id: int
    ray_grid_id: str
    path: str
    depth_kind: str  # "z_depth" | "ray_distance"
    pixel_domain: PixelDomain
    dtype: str  # "float32" | "float64"
    has_valid_mask: bool
    has_confidence: bool = False
    provenance: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        iid = _check_uint32(self.image_id, "depth_map.image_id")
        cid = _check_uint32(self.camera_id, "depth_map.camera_id")
        object.__setattr__(self, "image_id", iid)
        object.__setattr__(self, "camera_id", cid)
        _validate_ray_grid_id(self.ray_grid_id)
        _validate_relpath(self.path)
        if self.depth_kind not in DEPTH_KINDS:
            raise ValueError(f"depth_kind must be one of {DEPTH_KINDS}, got {self.depth_kind!r}")
        if not isinstance(self.pixel_domain, PixelDomain):
            raise ValueError("pixel_domain must be a PixelDomain")
        if self.dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"dtype must be one of {SUPPORTED_DTYPES}, got {self.dtype!r}")
        if not isinstance(self.has_valid_mask, bool):
            raise ValueError("has_valid_mask must be a bool")
        if not isinstance(self.has_confidence, bool):
            raise ValueError("has_confidence must be a bool")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out.update(
            {
                "image_id": self.image_id,
                "camera_id": self.camera_id,
                "ray_grid_id": self.ray_grid_id,
                "path": self.path,
                "depth_kind": self.depth_kind,
                "pixel_domain": self.pixel_domain.to_dict(),
                "dtype": self.dtype,
                "has_valid_mask": self.has_valid_mask,
                "has_confidence": self.has_confidence,
            }
        )
        if self.provenance is not None:
            out["provenance"] = self.provenance
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DepthMapMeta:
        if not isinstance(data, Mapping):
            raise ValueError("depth_map manifest entry must be a JSON object")
        known = {
            "image_id",
            "camera_id",
            "ray_grid_id",
            "path",
            "depth_kind",
            "pixel_domain",
            "dtype",
            "has_valid_mask",
            "has_confidence",
            "provenance",
        }
        for req in known - {"provenance", "has_confidence"}:
            if req not in data:
                raise ValueError(f"depth_map entry missing required key {req!r}")
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(
            image_id=data["image_id"],
            camera_id=data["camera_id"],
            ray_grid_id=data["ray_grid_id"],
            path=data["path"],
            depth_kind=data["depth_kind"],
            pixel_domain=PixelDomain.from_dict(data["pixel_domain"]),
            dtype=data["dtype"],
            has_valid_mask=data["has_valid_mask"],
            has_confidence=data.get("has_confidence", False),
            provenance=data.get("provenance"),
            extra=extra,
        )


@dataclass(frozen=True)
class RayGridHeader:
    version: int
    ray_grid_id: str
    binding: RayGridBinding
    width: int
    height: int
    ray_encoding: str
    origin_mode: str
    dtype: str
    has_valid_mask: bool
    data_offset: int
    expected_file_size: int


@dataclass(frozen=True)
class DepthMapHeader:
    version: int
    image_id: int
    camera_id: int
    ray_grid_id: str
    depth_kind: str
    width: int
    height: int
    dtype: str
    has_valid_mask: bool
    has_confidence: bool
    data_offset: int
    expected_file_size: int


@dataclass
class RayGrid:
    """Loaded ray grid arrays paired with validated metadata.

    ``rays`` has shape ``(H, W, 2)`` when ``meta.ray_encoding == "z_normalized"``
    (storing ``(rx, ry)`` with implicit ``rz = 1``), or ``(H, W, 3)`` when
    ``meta.ray_encoding == "unit_xyz"`` (unit-length ``(dx, dy, dz)``).
    ``origins`` is ``None`` when ``meta.origin_mode == "zero"``, or ``(H, W, 3)``.
    ``valid_mask`` is ``None`` or ``(H, W)`` boolean array.
    """

    meta: RayGridMeta
    rays: Any
    origins: Any | None = None
    valid_mask: Any | None = None


@dataclass
class DepthMap:
    """Loaded depth map arrays paired with validated metadata.

    ``values`` has shape ``(H, W)`` representing ``meta.depth_kind``
    (``"z_depth"`` or ``"ray_distance"``). ``confidence`` and ``valid_mask`` are optional
    ``(H, W)`` arrays (float and bool respectively).
    """

    meta: DepthMapMeta
    values: Any
    valid_mask: Any | None = None
    confidence: Any | None = None


@dataclass
class RayDepthManifests:
    ray_grids: dict[str, RayGridMeta] = field(default_factory=dict)
    depth_maps: dict[int, DepthMapMeta] = field(default_factory=dict)
    length_unit: str = DEFAULT_LENGTH_UNIT
    coordinate_frame: str = COORDINATE_FRAME


@dataclass(frozen=True)
class LegacyPointMapReport:
    found_paths: tuple[Path, ...]
    layout_known: bool
    gap_reason: str


@dataclass(frozen=True)
class LegacyPointMapView:
    image_id: int
    local_xyz: Any
    valid_mask: Any | None = None
    confidence: Any | None = None
    source_path: Path | None = None


# --------------------------------------------------------------------------- #
# legacy point_map policy (read-only compatibility for v0 .npy; refuse unknown layouts)
# --------------------------------------------------------------------------- #
def _is_legacy_v0_point_maps_dir(model_dir: Path) -> bool:
    idx_path = model_dir / "point_maps.json"
    if not idx_path.is_file() or idx_path.is_symlink():
        return False
    try:
        raw = json.loads(idx_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (
        isinstance(raw, dict)
        and "extension" not in raw
        and type(raw.get("version")) is int
        and raw.get("version") == 1
        and isinstance(raw.get("images"), dict)
    )


def detect_legacy_point_maps(model_dir: str | Path) -> LegacyPointMapReport:
    """Detect legacy ``point_map*`` sidecars (recognizing real v0 ``point_maps.json`` v1)."""
    d = Path(model_dir)
    candidates = ("point_map", "point_maps", "point_map.json", "point_maps.json")
    found = tuple(d / name for name in candidates if (d / name).exists())
    if _is_legacy_v0_point_maps_dir(d):
        return LegacyPointMapReport(
            found_paths=found,
            layout_known=True,
            gap_reason=(
                "Detected legacy v0 colmap4d.point_map layout "
                "(point_maps.json version=1 + point_maps/<IMAGE_ID>.npy); "
                "readable via colmap4d.point_map.load_point_map / read_point_map."
            ),
        )
    return LegacyPointMapReport(
        found_paths=found,
        layout_known=False,
        gap_reason=LEGACY_POINT_MAP_GAP_REASON,
    )


def read_legacy_point_map(
    model_dir: str | Path,
    image_id: int,
    *,
    reader: Callable[[Path, int], Any] | None = None,
) -> LegacyPointMapView:
    """Read-only compatibility hook for legacy experimental XYZ ``point_map`` artifacts.

    When ``reader=None``:
    - If ``model_dir`` contains a verified legacy v0 ``point_maps.json`` (``version = 1``),
      reads ``point_maps/<IMAGE_ID>.npy`` via :func:`colmap4d.point_map.load_point_map`.
    - Otherwise raises :class:`LegacyPointMapLayoutUnavailableError` rather than guessing
      an unknown layout.

    Callers with another external legacy layout may pass an explicit read-only
    ``reader(model_dir: Path, image_id: int)`` returning either:
      - ``local_xyz`` array of shape ``(H, W, 3)``, or
      - ``(local_xyz, valid_mask)`` or ``(local_xyz, valid_mask, confidence)`` tuple, or
      - a :class:`LegacyPointMapView`.
    """
    iid = _check_uint32(image_id, "image_id")
    d = Path(model_dir)
    if reader is None:
        if _is_legacy_v0_point_maps_dir(d):
            np = _require_numpy()
            from colmap4d.point_map import load_point_map

            arr = load_point_map(d, iid, mmap_mode="r")
            if arr is None:
                raise KeyError(f"image_id {iid} not indexed in legacy v0 {d / 'point_maps.json'}")
            xyz = np.array(arr, copy=True)
            mm = getattr(arr, "_mmap", None)
            if mm is not None:
                mm.close()
            mask = np.all(np.isfinite(xyz), axis=-1)
            return LegacyPointMapView(
                image_id=iid,
                local_xyz=xyz,
                valid_mask=mask,
                confidence=None,
                source_path=d / "point_maps" / f"{iid}.npy",
            )
        raise LegacyPointMapLayoutUnavailableError(LEGACY_POINT_MAP_GAP_REASON)
    np = _require_numpy()
    result = reader(d, iid)
    if isinstance(result, LegacyPointMapView):
        view = result
    elif isinstance(result, tuple):
        if len(result) == 2:
            view = LegacyPointMapView(image_id=iid, local_xyz=result[0], valid_mask=result[1])
        elif len(result) == 3:
            view = LegacyPointMapView(
                image_id=iid, local_xyz=result[0], valid_mask=result[1], confidence=result[2]
            )
        else:
            raise ValueError("legacy reader tuple must have 2 or 3 elements")
    else:
        view = LegacyPointMapView(image_id=iid, local_xyz=result)
    xyz = np.asarray(view.local_xyz)
    if xyz.ndim != 3 or xyz.shape[2] != 3:
        raise ValueError(f"legacy local_xyz must have shape (H, W, 3), got {xyz.shape}")
    h, w = xyz.shape[:2]
    mask = None
    if view.valid_mask is not None:
        mask = np.asarray(view.valid_mask, dtype=bool)
        if mask.shape != (h, w):
            raise ValueError(f"legacy valid_mask shape {mask.shape} != {(h, w)}")
    conf = None
    if view.confidence is not None:
        conf = np.asarray(view.confidence)
        if conf.shape != (h, w):
            raise ValueError(f"legacy confidence shape {conf.shape} != {(h, w)}")
    return LegacyPointMapView(
        image_id=iid,
        local_xyz=xyz,
        valid_mask=mask,
        confidence=conf,
        source_path=view.source_path,
    )


# --------------------------------------------------------------------------- #
# zero-dependency binary header readers
# --------------------------------------------------------------------------- #
def read_ray_grid_header(path: str | Path) -> RayGridHeader:
    """Read and validate the binary header + exact file size of a ``.c4ray`` file (zero-dep)."""
    p = Path(path)
    file_size = p.stat().st_size
    if file_size < _HEADER_STRUCT.size:
        raise ValueError(f"{p}: truncated .c4ray header ({file_size} bytes)")
    with p.open("rb") as fh:
        raw_head = fh.read(_HEADER_STRUCT.size)
        (
            magic,
            version,
            flags,
            dtype_code,
            enc_code,
            id_len,
            width,
            height,
            camera_id,
            image_id,
        ) = _HEADER_STRUCT.unpack(raw_head)
        if magic != RAY_GRID_MAGIC:
            raise ValueError(f"{p}: invalid .c4ray magic {magic!r}")
        if version != RAY_GRID_FORMAT_VERSION:
            raise ValueError(f"{p}: unsupported .c4ray version {version}")
        if flags & ~_RAY_FLAGS_KNOWN:
            raise ValueError(f"{p}: unknown .c4ray flags 0x{flags:04x}")
        dtype = _CODE_TO_DTYPE.get(dtype_code)
        if dtype is None:
            raise ValueError(f"{p}: unknown dtype_code {dtype_code}")
        ray_encoding = _CODE_TO_RAY_ENC.get(enc_code)
        if ray_encoding is None:
            raise ValueError(f"{p}: unknown ray_encoding_code {enc_code}")
        if id_len == 0 or id_len > 128:
            raise ValueError(f"{p}: invalid ray_grid_id byte length {id_len}")
        if width == 0 or height == 0:
            raise ValueError(f"{p}: invalid dimensions {width}x{height}")
        pad = _align8_pad(id_len)
        data_offset = _HEADER_STRUCT.size + id_len + pad
        if file_size < data_offset:
            raise ValueError(f"{p}: truncated ray_grid_id")
        raw_id = fh.read(id_len)
        raw_pad = fh.read(pad)
    if any(b != 0 for b in raw_pad):
        raise ValueError(f"{p}: non-zero alignment padding after ray_grid_id")
    try:
        ray_grid_id = raw_id.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{p}: ray_grid_id is not valid UTF-8") from exc
    _validate_ray_grid_id(ray_grid_id)

    has_origins = bool(flags & _RAY_FLAG_HAS_ORIGINS)
    has_valid_mask = bool(flags & _RAY_FLAG_HAS_VALID_MASK)
    is_image_scope = bool(flags & _RAY_FLAG_IMAGE_SCOPE)
    if not is_image_scope:
        if image_id != 0:
            raise ValueError(f"{p}: camera-scoped .c4ray must have header image_id=0")
        binding = RayGridBinding(scope="camera", camera_id=camera_id)
    else:
        binding = RayGridBinding(scope="image", camera_id=camera_id, image_id=image_id)

    elem_size = _DTYPE_ELEM_SIZE[dtype]
    channels = _RAY_ENC_CHANNELS[ray_encoding]
    pixels = width * height
    expected = data_offset + pixels * channels * elem_size
    if has_origins:
        expected += pixels * 3 * elem_size
    if has_valid_mask:
        expected += pixels
    if file_size != expected:
        raise ValueError(
            f"{p}: file size mismatch (actual {file_size} != expected {expected} bytes)"
        )
    return RayGridHeader(
        version=version,
        ray_grid_id=ray_grid_id,
        binding=binding,
        width=width,
        height=height,
        ray_encoding=ray_encoding,
        origin_mode="per_pixel" if has_origins else "zero",
        dtype=dtype,
        has_valid_mask=has_valid_mask,
        data_offset=data_offset,
        expected_file_size=expected,
    )


def read_depth_map_header(path: str | Path) -> DepthMapHeader:
    """Read and validate the binary header + exact file size of a ``.c4dep`` file (zero-dep)."""
    p = Path(path)
    file_size = p.stat().st_size
    if file_size < _HEADER_STRUCT.size:
        raise ValueError(f"{p}: truncated .c4dep header ({file_size} bytes)")
    with p.open("rb") as fh:
        raw_head = fh.read(_HEADER_STRUCT.size)
        (
            magic,
            version,
            flags,
            dtype_code,
            kind_code,
            id_len,
            width,
            height,
            camera_id,
            image_id,
        ) = _HEADER_STRUCT.unpack(raw_head)
        if magic != DEPTH_MAP_MAGIC:
            raise ValueError(f"{p}: invalid .c4dep magic {magic!r}")
        if version != DEPTH_MAP_FORMAT_VERSION:
            raise ValueError(f"{p}: unsupported .c4dep version {version}")
        if flags & ~_DEPTH_FLAGS_KNOWN:
            raise ValueError(f"{p}: unknown .c4dep flags 0x{flags:04x}")
        dtype = _CODE_TO_DTYPE.get(dtype_code)
        if dtype is None:
            raise ValueError(f"{p}: unknown dtype_code {dtype_code}")
        depth_kind = _CODE_TO_DEPTH_KIND.get(kind_code)
        if depth_kind is None:
            raise ValueError(f"{p}: unknown depth_kind_code {kind_code}")
        if id_len == 0 or id_len > 128:
            raise ValueError(f"{p}: invalid ray_grid_id byte length {id_len}")
        if width == 0 or height == 0:
            raise ValueError(f"{p}: invalid dimensions {width}x{height}")
        pad = _align8_pad(id_len)
        data_offset = _HEADER_STRUCT.size + id_len + pad
        if file_size < data_offset:
            raise ValueError(f"{p}: truncated ray_grid_id")
        raw_id = fh.read(id_len)
        raw_pad = fh.read(pad)
    if any(b != 0 for b in raw_pad):
        raise ValueError(f"{p}: non-zero alignment padding after ray_grid_id")
    try:
        ray_grid_id = raw_id.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{p}: ray_grid_id is not valid UTF-8") from exc
    _validate_ray_grid_id(ray_grid_id)

    has_valid_mask = bool(flags & _DEPTH_FLAG_HAS_VALID_MASK)
    has_confidence = bool(flags & _DEPTH_FLAG_HAS_CONFIDENCE)
    elem_size = _DTYPE_ELEM_SIZE[dtype]
    pixels = width * height
    expected = data_offset + pixels * elem_size
    if has_confidence:
        expected += pixels * elem_size
    if has_valid_mask:
        expected += pixels
    if file_size != expected:
        raise ValueError(
            f"{p}: file size mismatch (actual {file_size} != expected {expected} bytes)"
        )
    return DepthMapHeader(
        version=version,
        image_id=image_id,
        camera_id=camera_id,
        ray_grid_id=ray_grid_id,
        depth_kind=depth_kind,
        width=width,
        height=height,
        dtype=dtype,
        has_valid_mask=has_valid_mask,
        has_confidence=has_confidence,
        data_offset=data_offset,
        expected_file_size=expected,
    )


# --------------------------------------------------------------------------- #
# zero-dependency manifest I/O
# --------------------------------------------------------------------------- #
def _read_ray_grids_json(path: Path) -> tuple[dict[str, RayGridMeta], str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: manifest must be a JSON object")
    if raw.get("extension") != RAY_GRIDS_EXT_NAME:
        raise ValueError(f"{path}: unexpected extension {raw.get('extension')!r}")
    if raw.get("version") != RAY_GRID_FORMAT_VERSION:
        raise ValueError(f"{path}: unsupported version {raw.get('version')!r}")
    if raw.get("coordinate_frame", COORDINATE_FRAME) != COORDINATE_FRAME:
        raise ValueError(f"{path}: unsupported coordinate_frame {raw.get('coordinate_frame')!r}")
    entries = raw.get("ray_grids")
    if not isinstance(entries, dict):
        raise ValueError(f"{path}: 'ray_grids' must be a JSON object")
    out: dict[str, RayGridMeta] = {}
    for key, val in entries.items():
        meta = RayGridMeta.from_dict(val)
        if key != meta.ray_grid_id:
            raise ValueError(f"{path}: key {key!r} != entry ray_grid_id {meta.ray_grid_id!r}")
        out[key] = meta
    length_unit = raw.get("length_unit", DEFAULT_LENGTH_UNIT)
    if not isinstance(length_unit, str) or not length_unit:
        raise ValueError(f"{path}: invalid length_unit {length_unit!r}")
    return out, length_unit


def _read_depth_maps_json(path: Path) -> tuple[dict[int, DepthMapMeta], str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: manifest must be a JSON object")
    if raw.get("extension") != DEPTH_MAPS_EXT_NAME:
        raise ValueError(f"{path}: unexpected extension {raw.get('extension')!r}")
    if raw.get("version") != DEPTH_MAP_FORMAT_VERSION:
        raise ValueError(f"{path}: unsupported version {raw.get('version')!r}")
    if raw.get("coordinate_frame", COORDINATE_FRAME) != COORDINATE_FRAME:
        raise ValueError(f"{path}: unsupported coordinate_frame {raw.get('coordinate_frame')!r}")
    entries = raw.get("depth_maps")
    if not isinstance(entries, dict):
        raise ValueError(f"{path}: 'depth_maps' must be a JSON object")
    out: dict[int, DepthMapMeta] = {}
    for key, val in entries.items():
        meta = DepthMapMeta.from_dict(val)
        if str(meta.image_id) != key:
            raise ValueError(f"{path}: key {key!r} != entry image_id {meta.image_id}")
        out[meta.image_id] = meta
    length_unit = raw.get("length_unit", DEFAULT_LENGTH_UNIT)
    if not isinstance(length_unit, str) or not length_unit:
        raise ValueError(f"{path}: invalid length_unit {length_unit!r}")
    return out, length_unit


def load_ray_grids_manifest(model_dir: str | Path) -> dict[str, RayGridMeta]:
    path = Path(model_dir) / RAY_GRIDS_JSON
    if not path.exists():
        return {}
    grids, _ = _read_ray_grids_json(path)
    return grids


def load_depth_maps_manifest(model_dir: str | Path) -> dict[int, DepthMapMeta]:
    path = Path(model_dir) / DEPTH_MAPS_JSON
    if not path.exists():
        return {}
    maps, _ = _read_depth_maps_json(path)
    return maps


def load_ray_depth_manifests(model_dir: str | Path) -> RayDepthManifests:
    """Load both ``ray_grids.json`` and ``depth_maps.json`` (absent manifests yield empty maps)."""
    d = Path(model_dir)
    ray_path = d / RAY_GRIDS_JSON
    dep_path = d / DEPTH_MAPS_JSON
    ray_grids: dict[str, RayGridMeta] = {}
    depth_maps: dict[int, DepthMapMeta] = {}
    ray_unit: str | None = None
    dep_unit: str | None = None
    if ray_path.exists():
        ray_grids, ray_unit = _read_ray_grids_json(ray_path)
    if dep_path.exists():
        depth_maps, dep_unit = _read_depth_maps_json(dep_path)
    if ray_unit is not None and dep_unit is not None and ray_unit != dep_unit:
        raise ValueError(
            f"length_unit mismatch between {RAY_GRIDS_JSON} ({ray_unit!r}) "
            f"and {DEPTH_MAPS_JSON} ({dep_unit!r})"
        )
    unit = ray_unit or dep_unit or DEFAULT_LENGTH_UNIT
    return RayDepthManifests(ray_grids=ray_grids, depth_maps=depth_maps, length_unit=unit)


def _atomic_write_stream(path: Path, *, prefix: str, suffix: str, writer) -> Path:
    if path.is_symlink():
        raise ValueError(f"{path}: symlink is not allowed")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_tmp = tempfile.mkstemp(dir=path.parent, prefix=prefix, suffix=suffix)
    tmp_path = Path(raw_tmp)
    try:
        with os.fdopen(fd, "wb") as fh:
            writer(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def write_ray_grids_manifest(
    model_dir: str | Path,
    ray_grids: Mapping[str, RayGridMeta],
    *,
    length_unit: str = DEFAULT_LENGTH_UNIT,
) -> Path:
    if not isinstance(length_unit, str) or not length_unit:
        raise ValueError(f"invalid length_unit {length_unit!r}")
    d = Path(model_dir)
    d.mkdir(parents=True, exist_ok=True)
    payload = {
        "extension": RAY_GRIDS_EXT_NAME,
        "version": RAY_GRID_FORMAT_VERSION,
        "coordinate_frame": COORDINATE_FRAME,
        "axes": COORDINATE_AXES,
        "length_unit": length_unit,
        "ray_grids": {k: ray_grids[k].to_dict() for k in sorted(ray_grids)},
    }
    out = d / RAY_GRIDS_JSON
    raw = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8")
    return _atomic_write_stream(
        out, prefix=".ray_grids.", suffix=".json.tmp", writer=lambda fh: fh.write(raw)
    )


def write_depth_maps_manifest(
    model_dir: str | Path,
    depth_maps: Mapping[int, DepthMapMeta],
    *,
    length_unit: str = DEFAULT_LENGTH_UNIT,
) -> Path:
    if not isinstance(length_unit, str) or not length_unit:
        raise ValueError(f"invalid length_unit {length_unit!r}")
    d = Path(model_dir)
    d.mkdir(parents=True, exist_ok=True)
    payload = {
        "extension": DEPTH_MAPS_EXT_NAME,
        "version": DEPTH_MAP_FORMAT_VERSION,
        "coordinate_frame": COORDINATE_FRAME,
        "length_unit": length_unit,
        "depth_maps": {str(k): depth_maps[k].to_dict() for k in sorted(depth_maps)},
    }
    out = d / DEPTH_MAPS_JSON
    raw = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8")
    return _atomic_write_stream(
        out, prefix=".depth_maps.", suffix=".json.tmp", writer=lambda fh: fh.write(raw)
    )


# --------------------------------------------------------------------------- #
# header <-> manifest & pair cross-checks (zero-dep)
# --------------------------------------------------------------------------- #
def _check_ray_header_matches_meta(header: RayGridHeader, meta: RayGridMeta) -> None:
    if header.ray_grid_id != meta.ray_grid_id:
        raise ValueError(
            f"ray_grid header id {header.ray_grid_id!r} != manifest {meta.ray_grid_id!r}"
        )
    if header.binding != meta.binding:
        raise ValueError(f"ray_grid header binding {header.binding} != manifest {meta.binding}")
    if header.width != meta.pixel_domain.width or header.height != meta.pixel_domain.height:
        raise ValueError(
            f"ray_grid header shape ({header.height}, {header.width}) != "
            f"pixel_domain ({meta.pixel_domain.height}, {meta.pixel_domain.width})"
        )
    if header.ray_encoding != meta.ray_encoding:
        raise ValueError(
            f"ray_grid header ray_encoding {header.ray_encoding!r} != "
            f"manifest {meta.ray_encoding!r}"
        )
    if header.origin_mode != meta.origin_mode:
        raise ValueError(
            f"ray_grid header origin_mode {header.origin_mode!r} != manifest {meta.origin_mode!r}"
        )
    if header.dtype != meta.dtype:
        raise ValueError(f"ray_grid header dtype {header.dtype!r} != manifest {meta.dtype!r}")
    if header.has_valid_mask != meta.has_valid_mask:
        raise ValueError(
            f"ray_grid header has_valid_mask {header.has_valid_mask} != "
            f"manifest {meta.has_valid_mask}"
        )


def _check_depth_header_matches_meta(header: DepthMapHeader, meta: DepthMapMeta) -> None:
    if header.image_id != meta.image_id:
        raise ValueError(f"depth_map header image_id {header.image_id} != manifest {meta.image_id}")
    if header.camera_id != meta.camera_id:
        raise ValueError(
            f"depth_map header camera_id {header.camera_id} != manifest {meta.camera_id}"
        )
    if header.ray_grid_id != meta.ray_grid_id:
        raise ValueError(
            f"depth_map header ray_grid_id {header.ray_grid_id!r} != manifest {meta.ray_grid_id!r}"
        )
    if header.depth_kind != meta.depth_kind:
        raise ValueError(
            f"depth_map header depth_kind {header.depth_kind!r} != manifest {meta.depth_kind!r}"
        )
    if header.width != meta.pixel_domain.width or header.height != meta.pixel_domain.height:
        raise ValueError(
            f"depth_map header shape ({header.height}, {header.width}) != "
            f"pixel_domain ({meta.pixel_domain.height}, {meta.pixel_domain.width})"
        )
    if header.dtype != meta.dtype:
        raise ValueError(f"depth_map header dtype {header.dtype!r} != manifest {meta.dtype!r}")
    if header.has_valid_mask != meta.has_valid_mask:
        raise ValueError(
            f"depth_map header has_valid_mask {header.has_valid_mask} != "
            f"manifest {meta.has_valid_mask}"
        )
    if header.has_confidence != meta.has_confidence:
        raise ValueError(
            f"depth_map header has_confidence {header.has_confidence} != "
            f"manifest {meta.has_confidence}"
        )


def check_ray_depth_compatibility(
    ray_meta: RayGridMeta,
    depth_meta: DepthMapMeta,
    *,
    base_model: BaseModel | None = None,
) -> None:
    """Strictly verify identity, scope, and explicit pixel domain between depth_map & ray_grid."""
    if depth_meta.ray_grid_id != ray_meta.ray_grid_id:
        raise ValueError(
            f"depth_map for image {depth_meta.image_id} references ray_grid_id "
            f"{depth_meta.ray_grid_id!r}, not {ray_meta.ray_grid_id!r}"
        )
    if not ray_meta.binding.allows(image_id=depth_meta.image_id, camera_id=depth_meta.camera_id):
        raise ValueError(
            f"ray_grid {ray_meta.ray_grid_id!r} ({ray_meta.binding}) does not permit "
            f"image_id={depth_meta.image_id}, camera_id={depth_meta.camera_id}"
        )
    if not depth_meta.pixel_domain.matches(ray_meta.pixel_domain):
        raise ValueError(
            f"pixel_domain mismatch between depth_map (image {depth_meta.image_id}) and "
            f"ray_grid {ray_meta.ray_grid_id!r}; matching (H, W) shape alone never implies "
            f"the same pixel domain"
        )
    if base_model is not None:
        _check_against_base_model_depth(depth_meta, base_model)
        _check_against_base_model_ray(ray_meta, base_model)


def _check_against_base_model_ray(ray_meta: RayGridMeta, base_model: BaseModel) -> None:
    cam = base_model.cameras.get(ray_meta.binding.camera_id)
    if cam is None:
        raise ValueError(
            f"ray_grid {ray_meta.ray_grid_id!r} references missing CAMERA_ID "
            f"{ray_meta.binding.camera_id}"
        )
    if (
        ray_meta.pixel_domain.source_width != cam.width
        or ray_meta.pixel_domain.source_height != cam.height
    ):
        raise ValueError(
            f"ray_grid {ray_meta.ray_grid_id!r} source dimensions "
            f"({ray_meta.pixel_domain.source_width}x{ray_meta.pixel_domain.source_height}) != "
            f"camera {cam.id} ({cam.width}x{cam.height})"
        )
    if ray_meta.binding.scope == "image":
        assert ray_meta.binding.image_id is not None
        img = base_model.images.get(ray_meta.binding.image_id)
        if img is None:
            raise ValueError(
                f"image-scoped ray_grid {ray_meta.ray_grid_id!r} references missing IMAGE_ID "
                f"{ray_meta.binding.image_id}"
            )
        if img.camera_id != ray_meta.binding.camera_id:
            raise ValueError(
                f"image-scoped ray_grid {ray_meta.ray_grid_id!r} camera_id "
                f"{ray_meta.binding.camera_id} != image {img.id} camera_id {img.camera_id}"
            )


def _check_against_base_model_depth(depth_meta: DepthMapMeta, base_model: BaseModel) -> None:
    img = base_model.images.get(depth_meta.image_id)
    if img is None:
        raise ValueError(f"depth_map references missing IMAGE_ID {depth_meta.image_id}")
    if img.camera_id != depth_meta.camera_id:
        raise ValueError(
            f"depth_map for image {depth_meta.image_id} declares camera_id "
            f"{depth_meta.camera_id} != model image camera_id {img.camera_id}"
        )
    cam = base_model.cameras.get(depth_meta.camera_id)
    if cam is None:
        raise ValueError(
            f"depth_map for image {depth_meta.image_id} references missing CAMERA_ID "
            f"{depth_meta.camera_id}"
        )
    if (
        depth_meta.pixel_domain.source_width != cam.width
        or depth_meta.pixel_domain.source_height != cam.height
    ):
        raise ValueError(
            f"depth_map for image {depth_meta.image_id} source dimensions "
            f"({depth_meta.pixel_domain.source_width}x{depth_meta.pixel_domain.source_height}) != "
            f"camera {cam.id} ({cam.width}x{cam.height})"
        )


# --------------------------------------------------------------------------- #
# optional NumPy array validation & binary file I/O
# --------------------------------------------------------------------------- #
def _normalize_dtype_name(dtype: str | None, arr: Any) -> str:
    if dtype is None:
        name = str(arr.dtype)
        if name in SUPPORTED_DTYPES:
            return name
        raise ValueError(f"array dtype must be float32 or float64 (or specify dtype), got {name!r}")
    if dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"dtype must be one of {SUPPORTED_DTYPES}, got {dtype!r}")
    return dtype


def _validate_ray_arrays(
    *,
    rays: Any,
    ray_encoding: str,
    origins: Any | None,
    valid_mask: Any | None,
    dtype_name: str,
) -> tuple[Any, Any | None, Any | None]:
    np = _require_numpy()
    if ray_encoding not in RAY_ENCODINGS:
        raise ValueError(f"ray_encoding must be one of {RAY_ENCODINGS}, got {ray_encoding!r}")
    channels = _RAY_ENC_CHANNELS[ray_encoding]
    rays_arr = np.ascontiguousarray(rays, dtype=np.dtype(_DTYPE_LE_STR[dtype_name]))
    if rays_arr.ndim != 3 or rays_arr.shape[2] != channels:
        raise ValueError(
            f"rays for ray_encoding={ray_encoding!r} must have shape (H, W, {channels}), "
            f"got {rays_arr.shape}"
        )
    h, w = rays_arr.shape[:2]
    if h == 0 or w == 0:
        raise ValueError(f"rays must be non-empty, got shape {rays_arr.shape}")

    mask_arr = None
    if valid_mask is not None:
        mask_arr = np.ascontiguousarray(valid_mask, dtype=bool)
        if mask_arr.shape != (h, w):
            raise ValueError(f"valid_mask shape {mask_arr.shape} != {(h, w)}")

    origins_arr = None
    if origins is not None:
        origins_arr = np.ascontiguousarray(origins, dtype=np.dtype(_DTYPE_LE_STR[dtype_name]))
        if origins_arr.shape != (h, w, 3):
            raise ValueError(f"origins must have shape {(h, w, 3)}, got {origins_arr.shape}")

    active_rays = rays_arr[mask_arr] if mask_arr is not None else rays_arr.reshape(-1, channels)
    if active_rays.size:
        if not np.all(np.isfinite(active_rays)):
            raise ValueError("valid ray_grid pixels contain non-finite ray values")
        if ray_encoding == "unit_xyz":
            norms = np.linalg.norm(active_rays.astype(np.float64), axis=-1)
            tol = _UNIT_NORM_TOL[dtype_name]
            max_err = float(np.max(np.abs(norms - 1.0)))
            if max_err > tol:
                raise ValueError(
                    "unit_xyz ray directions must be unit length "
                    f"(max |‖d‖-1|={max_err:.3e} > {tol})"
                )

    if origins_arr is not None:
        active_orig = origins_arr[mask_arr] if mask_arr is not None else origins_arr.reshape(-1, 3)
        if active_orig.size and not np.all(np.isfinite(active_orig)):
            raise ValueError("valid ray_grid pixels contain non-finite origin values")

    return rays_arr, origins_arr, mask_arr


def _validate_depth_arrays(
    *,
    values: Any,
    depth_kind: str,
    valid_mask: Any | None,
    confidence: Any | None,
    dtype_name: str,
) -> tuple[Any, Any | None, Any | None]:
    np = _require_numpy()
    if depth_kind not in DEPTH_KINDS:
        raise ValueError(f"depth_kind must be one of {DEPTH_KINDS}, got {depth_kind!r}")
    val_arr = np.ascontiguousarray(values, dtype=np.dtype(_DTYPE_LE_STR[dtype_name]))
    if val_arr.ndim != 2 or val_arr.shape[0] == 0 or val_arr.shape[1] == 0:
        raise ValueError(f"depth values must have non-empty shape (H, W), got {val_arr.shape}")
    h, w = val_arr.shape

    mask_arr = None
    if valid_mask is not None:
        mask_arr = np.ascontiguousarray(valid_mask, dtype=bool)
        if mask_arr.shape != (h, w):
            raise ValueError(f"valid_mask shape {mask_arr.shape} != {(h, w)}")

    conf_arr = None
    if confidence is not None:
        conf_arr = np.ascontiguousarray(confidence, dtype=np.dtype(_DTYPE_LE_STR[dtype_name]))
        if conf_arr.shape != (h, w):
            raise ValueError(f"confidence shape {conf_arr.shape} != {(h, w)}")

    active_vals = val_arr[mask_arr] if mask_arr is not None else val_arr.reshape(-1)
    if active_vals.size:
        if not np.all(np.isfinite(active_vals)):
            raise ValueError("valid depth_map pixels contain non-finite values")
        if depth_kind == "ray_distance" and not np.all(active_vals > 0.0):
            raise ValueError("ray_distance depth_map requires strictly positive values (> 0)")

    if conf_arr is not None:
        active_conf = conf_arr[mask_arr] if mask_arr is not None else conf_arr.reshape(-1)
        if active_conf.size and not np.all(np.isfinite(active_conf)):
            raise ValueError("valid depth_map pixels contain non-finite confidence values")

    return val_arr, mask_arr, conf_arr


def write_ray_grid_file(
    path: str | Path,
    *,
    ray_grid_id: str,
    binding: RayGridBinding,
    rays: Any,
    ray_encoding: str = "z_normalized",
    origins: Any | None = None,
    valid_mask: Any | None = None,
    dtype: str | None = None,
) -> Path:
    """Write one binary ``.c4ray`` file (little-endian, 8-byte aligned payload)."""
    np = _require_numpy()
    _validate_ray_grid_id(ray_grid_id)
    if not isinstance(binding, RayGridBinding):
        raise ValueError("binding must be a RayGridBinding")
    raw_rays = np.asarray(rays)
    dtype_name = _normalize_dtype_name(dtype, raw_rays)
    rays_arr, origins_arr, mask_arr = _validate_ray_arrays(
        rays=raw_rays,
        ray_encoding=ray_encoding,
        origins=origins,
        valid_mask=valid_mask,
        dtype_name=dtype_name,
    )
    h, w = rays_arr.shape[:2]
    id_bytes = ray_grid_id.encode("utf-8")
    pad = _align8_pad(len(id_bytes))
    flags = 0
    if origins_arr is not None:
        flags |= _RAY_FLAG_HAS_ORIGINS
    if mask_arr is not None:
        flags |= _RAY_FLAG_HAS_VALID_MASK
    if binding.scope == "image":
        flags |= _RAY_FLAG_IMAGE_SCOPE
    header_image_id = 0 if binding.scope == "camera" else int(binding.image_id or 0)

    head = _HEADER_STRUCT.pack(
        RAY_GRID_MAGIC,
        RAY_GRID_FORMAT_VERSION,
        flags,
        _DTYPE_TO_CODE[dtype_name],
        _RAY_ENC_TO_CODE[ray_encoding],
        len(id_bytes),
        w,
        h,
        binding.camera_id,
        header_image_id,
    )
    out = Path(path)

    def _write(fh) -> None:
        fh.write(head)
        fh.write(id_bytes)
        if pad:
            fh.write(b"\x00" * pad)
        fh.write(rays_arr.tobytes(order="C"))
        if origins_arr is not None:
            fh.write(origins_arr.tobytes(order="C"))
        if mask_arr is not None:
            fh.write(mask_arr.astype(np.uint8, copy=False).tobytes(order="C"))

    return _atomic_write_stream(out, prefix=f".{out.stem}.", suffix=".c4ray.tmp", writer=_write)


def rewrite_ray_grid_file_identity(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    ray_grid_id: str,
    binding: RayGridBinding,
) -> RayGridHeader:
    """Zero-dep, bit-exact copy of a ``.c4ray`` updating header ``ray_grid_id`` and ``binding``."""
    _validate_ray_grid_id(ray_grid_id)
    if not isinstance(binding, RayGridBinding):
        raise ValueError("binding must be a RayGridBinding")
    src = Path(src_path)
    dst = Path(dst_path)
    old = read_ray_grid_header(src)

    id_bytes = ray_grid_id.encode("utf-8")
    pad = _align8_pad(len(id_bytes))
    flags = 0
    if old.origin_mode == "per_pixel":
        flags |= _RAY_FLAG_HAS_ORIGINS
    if old.has_valid_mask:
        flags |= _RAY_FLAG_HAS_VALID_MASK
    if binding.scope == "image":
        flags |= _RAY_FLAG_IMAGE_SCOPE
    header_image_id = 0 if binding.scope == "camera" else int(binding.image_id or 0)

    head = _HEADER_STRUCT.pack(
        RAY_GRID_MAGIC,
        RAY_GRID_FORMAT_VERSION,
        flags,
        _DTYPE_TO_CODE[old.dtype],
        _RAY_ENC_TO_CODE[old.ray_encoding],
        len(id_bytes),
        old.width,
        old.height,
        binding.camera_id,
        header_image_id,
    )

    def _write(fh) -> None:
        fh.write(head)
        fh.write(id_bytes)
        if pad:
            fh.write(b"\x00" * pad)
        with src.open("rb") as src_fh:
            src_fh.seek(old.data_offset)
            remaining = old.expected_file_size - old.data_offset
            while remaining > 0:
                chunk = src_fh.read(min(1024 * 1024, remaining))
                if not chunk:
                    raise ValueError(f"{src}: unexpected EOF while copying .c4ray payload")
                fh.write(chunk)
                remaining -= len(chunk)

    _atomic_write_stream(dst, prefix=f".{dst.stem}.", suffix=".c4ray.tmp", writer=_write)
    return read_ray_grid_header(dst)


def read_ray_grid_file(
    path: str | Path,
    *,
    validate_values: bool = True,
) -> tuple[RayGridHeader, Any, Any | None, Any | None]:
    """Read one ``.c4ray`` binary file, returning ``(header, rays, origins, valid_mask)``."""
    np = _require_numpy()
    header = read_ray_grid_header(path)
    data = Path(path).read_bytes()
    if len(data) != header.expected_file_size:
        raise ValueError(
            f"{path}: size changed during read ({len(data)} != {header.expected_file_size})"
        )
    off = header.data_offset
    np_dtype = np.dtype(_DTYPE_LE_STR[header.dtype])
    channels = _RAY_ENC_CHANNELS[header.ray_encoding]
    pixels = header.height * header.width

    rays_nbytes = pixels * channels * np_dtype.itemsize
    rays = np.frombuffer(data, dtype=np_dtype, count=pixels * channels, offset=off).reshape(
        header.height, header.width, channels
    )
    rays = rays.copy()
    off += rays_nbytes

    origins = None
    if header.origin_mode == "per_pixel":
        orig_nbytes = pixels * 3 * np_dtype.itemsize
        origins = (
            np.frombuffer(data, dtype=np_dtype, count=pixels * 3, offset=off)
            .reshape(header.height, header.width, 3)
            .copy()
        )
        off += orig_nbytes

    valid_mask = None
    if header.has_valid_mask:
        raw_mask = np.frombuffer(data, dtype=np.uint8, count=pixels, offset=off).reshape(
            header.height, header.width
        )
        if not np.all((raw_mask == 0) | (raw_mask == 1)):
            raise ValueError(f"{path}: valid_mask bytes must be strictly 0 or 1")
        valid_mask = raw_mask.astype(bool)
        off += pixels

    if validate_values:
        _validate_ray_arrays(
            rays=rays,
            ray_encoding=header.ray_encoding,
            origins=origins,
            valid_mask=valid_mask,
            dtype_name=header.dtype,
        )
    return header, rays, origins, valid_mask


def write_depth_map_file(
    path: str | Path,
    *,
    image_id: int,
    camera_id: int,
    ray_grid_id: str,
    depth_kind: str,
    values: Any,
    valid_mask: Any | None = None,
    confidence: Any | None = None,
    dtype: str | None = None,
) -> Path:
    """Deprecated standalone ``.c4dep`` writer; new writes should use unified ``point_map``."""
    warnings.warn(
        "write_depth_map_file() is deprecated: new writes should use unified "
        "colmap4d.write_point_map_file(..., fields=('D',)) instead of standalone .c4dep files.",
        DeprecationWarning,
        stacklevel=2,
    )
    np = _require_numpy()
    iid = _check_uint32(image_id, "image_id")
    cid = _check_uint32(camera_id, "camera_id")
    _validate_ray_grid_id(ray_grid_id)
    raw_vals = np.asarray(values)
    dtype_name = _normalize_dtype_name(dtype, raw_vals)
    val_arr, mask_arr, conf_arr = _validate_depth_arrays(
        values=raw_vals,
        depth_kind=depth_kind,
        valid_mask=valid_mask,
        confidence=confidence,
        dtype_name=dtype_name,
    )
    h, w = val_arr.shape
    id_bytes = ray_grid_id.encode("utf-8")
    pad = _align8_pad(len(id_bytes))
    flags = 0
    if mask_arr is not None:
        flags |= _DEPTH_FLAG_HAS_VALID_MASK
    if conf_arr is not None:
        flags |= _DEPTH_FLAG_HAS_CONFIDENCE

    head = _HEADER_STRUCT.pack(
        DEPTH_MAP_MAGIC,
        DEPTH_MAP_FORMAT_VERSION,
        flags,
        _DTYPE_TO_CODE[dtype_name],
        _DEPTH_KIND_TO_CODE[depth_kind],
        len(id_bytes),
        w,
        h,
        cid,
        iid,
    )
    out = Path(path)

    def _write(fh) -> None:
        fh.write(head)
        fh.write(id_bytes)
        if pad:
            fh.write(b"\x00" * pad)
        fh.write(val_arr.tobytes(order="C"))
        if conf_arr is not None:
            fh.write(conf_arr.tobytes(order="C"))
        if mask_arr is not None:
            fh.write(mask_arr.astype(np.uint8, copy=False).tobytes(order="C"))

    return _atomic_write_stream(out, prefix=f".{out.stem}.", suffix=".c4dep.tmp", writer=_write)


def read_depth_map_file(
    path: str | Path,
    *,
    validate_values: bool = True,
) -> tuple[DepthMapHeader, Any, Any | None, Any | None]:
    """Read one ``.c4dep`` binary file, returning ``(header, values, valid_mask, confidence)``."""
    np = _require_numpy()
    header = read_depth_map_header(path)
    data = Path(path).read_bytes()
    if len(data) != header.expected_file_size:
        raise ValueError(
            f"{path}: size changed during read ({len(data)} != {header.expected_file_size})"
        )
    off = header.data_offset
    np_dtype = np.dtype(_DTYPE_LE_STR[header.dtype])
    pixels = header.height * header.width
    val_nbytes = pixels * np_dtype.itemsize

    values = (
        np.frombuffer(data, dtype=np_dtype, count=pixels, offset=off)
        .reshape(header.height, header.width)
        .copy()
    )
    off += val_nbytes

    confidence = None
    if header.has_confidence:
        confidence = (
            np.frombuffer(data, dtype=np_dtype, count=pixels, offset=off)
            .reshape(header.height, header.width)
            .copy()
        )
        off += val_nbytes

    valid_mask = None
    if header.has_valid_mask:
        raw_mask = np.frombuffer(data, dtype=np.uint8, count=pixels, offset=off).reshape(
            header.height, header.width
        )
        if not np.all((raw_mask == 0) | (raw_mask == 1)):
            raise ValueError(f"{path}: valid_mask bytes must be strictly 0 or 1")
        valid_mask = raw_mask.astype(bool)
        off += pixels

    if validate_values:
        _validate_depth_arrays(
            values=values,
            depth_kind=header.depth_kind,
            valid_mask=valid_mask,
            confidence=confidence,
            dtype_name=header.dtype,
        )
    return header, values, valid_mask, confidence


# --------------------------------------------------------------------------- #
# model-directory per-image / per-grid read & write APIs
# --------------------------------------------------------------------------- #
def write_ray_grid(
    model_dir: str | Path,
    *,
    ray_grid_id: str,
    binding: RayGridBinding,
    pixel_domain: PixelDomain,
    rays: Any,
    ray_encoding: str = "z_normalized",
    origins: Any | None = None,
    valid_mask: Any | None = None,
    dtype: str | None = None,
    relpath: str | None = None,
    provenance: str | None = None,
    length_unit: str = DEFAULT_LENGTH_UNIT,
    extra: Mapping[str, Any] | None = None,
) -> RayGridMeta:
    """Write a ray grid binary file and upsert its entry in ``ray_grids.json``."""
    np = _require_numpy()
    _validate_ray_grid_id(ray_grid_id)
    raw_rays = np.asarray(rays)
    dtype_name = _normalize_dtype_name(dtype, raw_rays)
    if raw_rays.ndim != 3 or raw_rays.shape[:2] != (pixel_domain.height, pixel_domain.width):
        raise ValueError(
            f"rays spatial shape {raw_rays.shape[:2]} != pixel_domain "
            f"({pixel_domain.height}, {pixel_domain.width})"
        )
    d = Path(model_dir)
    d.mkdir(parents=True, exist_ok=True)
    rel = f"ray_grids/{ray_grid_id}.c4ray" if relpath is None else _validate_relpath(relpath)
    target = _resolve_safe_path(d, rel, for_write=True)
    write_ray_grid_file(
        target,
        ray_grid_id=ray_grid_id,
        binding=binding,
        rays=raw_rays,
        ray_encoding=ray_encoding,
        origins=origins,
        valid_mask=valid_mask,
        dtype=dtype_name,
    )
    meta = RayGridMeta(
        ray_grid_id=ray_grid_id,
        path=rel,
        binding=binding,
        pixel_domain=pixel_domain,
        ray_encoding=ray_encoding,
        origin_mode="per_pixel" if origins is not None else "zero",
        dtype=dtype_name,
        has_valid_mask=valid_mask is not None,
        provenance=provenance,
        extra=dict(extra) if extra else {},
    )
    existing: dict[str, RayGridMeta] = {}
    ray_manifest_path = d / RAY_GRIDS_JSON
    if ray_manifest_path.exists():
        existing, existing_unit = _read_ray_grids_json(ray_manifest_path)
        if existing_unit != length_unit:
            raise ValueError(
                f"length_unit {length_unit!r} conflicts with existing {RAY_GRIDS_JSON} "
                f"unit {existing_unit!r}"
            )
    existing[ray_grid_id] = meta
    write_ray_grids_manifest(d, existing, length_unit=length_unit)
    return meta


def write_depth_map(
    model_dir: str | Path,
    *,
    image_id: int,
    camera_id: int,
    ray_grid_id: str,
    depth_kind: str,
    pixel_domain: PixelDomain,
    values: Any,
    valid_mask: Any | None = None,
    confidence: Any | None = None,
    dtype: str | None = None,
    relpath: str | None = None,
    provenance: str | None = None,
    length_unit: str = DEFAULT_LENGTH_UNIT,
    extra: Mapping[str, Any] | None = None,
    check_ray_grid: bool = True,
) -> DepthMapMeta:
    """Deprecated standalone ``depth_map`` writer; new writes should use unified ``point_map``."""
    warnings.warn(
        "write_depth_map() is deprecated: new writes should use unified "
        "colmap4d.write_unified_point_map(..., fields=('D',)) instead of standalone depth_maps.",
        DeprecationWarning,
        stacklevel=2,
    )
    np = _require_numpy()
    iid = _check_uint32(image_id, "image_id")
    cid = _check_uint32(camera_id, "camera_id")
    _validate_ray_grid_id(ray_grid_id)
    raw_vals = np.asarray(values)
    dtype_name = _normalize_dtype_name(dtype, raw_vals)
    if raw_vals.ndim != 2 or raw_vals.shape != (pixel_domain.height, pixel_domain.width):
        raise ValueError(
            f"depth values shape {raw_vals.shape} != pixel_domain "
            f"({pixel_domain.height}, {pixel_domain.width})"
        )
    d = Path(model_dir)
    d.mkdir(parents=True, exist_ok=True)
    rel = f"depth_maps/image_{iid}.c4dep" if relpath is None else _validate_relpath(relpath)
    meta = DepthMapMeta(
        image_id=iid,
        camera_id=cid,
        ray_grid_id=ray_grid_id,
        path=rel,
        depth_kind=depth_kind,
        pixel_domain=pixel_domain,
        dtype=dtype_name,
        has_valid_mask=valid_mask is not None,
        has_confidence=confidence is not None,
        provenance=provenance,
        extra=dict(extra) if extra else {},
    )
    if check_ray_grid:
        ray_grids = load_ray_grids_manifest(d)
        if ray_grid_id not in ray_grids:
            raise ValueError(
                f"referenced ray_grid_id {ray_grid_id!r} not found in {RAY_GRIDS_JSON}; "
                "write the ray grid first (classic COLMAP intrinsics are never used as fallback)"
            )
        check_ray_depth_compatibility(ray_grids[ray_grid_id], meta)

    target = _resolve_safe_path(d, rel, for_write=True)
    write_depth_map_file(
        target,
        image_id=iid,
        camera_id=cid,
        ray_grid_id=ray_grid_id,
        depth_kind=depth_kind,
        values=raw_vals,
        valid_mask=valid_mask,
        confidence=confidence,
        dtype=dtype_name,
    )
    existing: dict[int, DepthMapMeta] = {}
    dep_manifest_path = d / DEPTH_MAPS_JSON
    if dep_manifest_path.exists():
        existing, existing_unit = _read_depth_maps_json(dep_manifest_path)
        if existing_unit != length_unit:
            raise ValueError(
                f"length_unit {length_unit!r} conflicts with existing {DEPTH_MAPS_JSON} "
                f"unit {existing_unit!r}"
            )
    existing[iid] = meta
    write_depth_maps_manifest(d, existing, length_unit=length_unit)
    return meta


def read_ray_grid(
    model_dir: str | Path,
    ray_grid_id: str,
    *,
    base_model: BaseModel | None = None,
    validate_values: bool = True,
) -> RayGrid:
    """Read a single ray grid by ``ray_grid_id`` without loading any other grid."""
    _validate_ray_grid_id(ray_grid_id)
    d = Path(model_dir)
    ray_grids = load_ray_grids_manifest(d)
    if ray_grid_id not in ray_grids:
        raise KeyError(f"ray_grid_id {ray_grid_id!r} not found in {d / RAY_GRIDS_JSON}")
    meta = ray_grids[ray_grid_id]
    if base_model is not None:
        _check_against_base_model_ray(meta, base_model)
    path = _resolve_safe_path(d, meta.path)
    header, rays, origins, valid_mask = read_ray_grid_file(path, validate_values=validate_values)
    _check_ray_header_matches_meta(header, meta)
    return RayGrid(meta=meta, rays=rays, origins=origins, valid_mask=valid_mask)


def read_depth_map(
    model_dir: str | Path,
    image_id: int,
    *,
    base_model: BaseModel | None = None,
    validate_values: bool = True,
) -> DepthMap:
    """Read a single depth map by ``image_id`` without loading any other image."""
    iid = _check_uint32(image_id, "image_id")
    d = Path(model_dir)
    depth_maps = load_depth_maps_manifest(d)
    if iid not in depth_maps:
        raise KeyError(f"image_id {iid} not found in {d / DEPTH_MAPS_JSON}")
    meta = depth_maps[iid]
    if base_model is not None:
        _check_against_base_model_depth(meta, base_model)
    path = _resolve_safe_path(d, meta.path)
    header, values, valid_mask, confidence = read_depth_map_file(
        path, validate_values=validate_values
    )
    _check_depth_header_matches_meta(header, meta)
    return DepthMap(meta=meta, values=values, valid_mask=valid_mask, confidence=confidence)


def read_image_ray_depth(
    model_dir: str | Path,
    image_id: int,
    *,
    base_model: BaseModel | None = None,
    validate_values: bool = True,
) -> tuple[RayGrid, DepthMap]:
    """Read ONE image's depth map and its explicitly referenced ray grid (no XYZ materialization).

    Opens only the manifests, the single ``.c4dep`` file for ``image_id``, and its referenced
    ``.c4ray`` file. Strictly validates identity, binding scope, and explicit ``pixel_domain``.
    """
    iid = _check_uint32(image_id, "image_id")
    d = Path(model_dir)
    manifests = load_ray_depth_manifests(d)
    if iid not in manifests.depth_maps:
        raise KeyError(f"image_id {iid} not found in {d / DEPTH_MAPS_JSON}")
    dep_meta = manifests.depth_maps[iid]
    if dep_meta.ray_grid_id not in manifests.ray_grids:
        raise ValueError(
            f"depth_map for image {iid} references missing ray_grid_id {dep_meta.ray_grid_id!r}; "
            "classic COLMAP intrinsics are never used as a silent fallback"
        )
    ray_meta = manifests.ray_grids[dep_meta.ray_grid_id]
    check_ray_depth_compatibility(ray_meta, dep_meta, base_model=base_model)

    ray_path = _resolve_safe_path(d, ray_meta.path)
    dep_path = _resolve_safe_path(d, dep_meta.path)
    ray_head, rays, origins, ray_mask = read_ray_grid_file(
        ray_path, validate_values=validate_values
    )
    _check_ray_header_matches_meta(ray_head, ray_meta)
    dep_head, values, dep_mask, confidence = read_depth_map_file(
        dep_path, validate_values=validate_values
    )
    _check_depth_header_matches_meta(dep_head, dep_meta)
    return (
        RayGrid(meta=ray_meta, rays=rays, origins=origins, valid_mask=ray_mask),
        DepthMap(meta=dep_meta, values=values, valid_mask=dep_mask, confidence=confidence),
    )


# --------------------------------------------------------------------------- #
# validation suite (zero-dep by default; check_arrays=True uses optional NumPy)
# --------------------------------------------------------------------------- #
def validate_ray_depth(
    model_dir: str | Path,
    *,
    base_model: BaseModel | None = None,
    check_arrays: bool = False,
) -> list[Problem]:
    """Validate optional ``ray_grid`` / ``depth_map`` sidecars in ``model_dir``.

    Returns ``[]`` immediately when neither ``ray_grids.json`` nor ``depth_maps.json`` is
    present (zero impact on v1.0 models). Never falls back to COLMAP camera intrinsics and
    never infers pixel-domain equality from array shape alone.
    """
    d = Path(model_dir)
    ray_json = d / RAY_GRIDS_JSON
    dep_json = d / DEPTH_MAPS_JSON
    if not ray_json.exists() and not dep_json.exists():
        return []

    problems: list[Problem] = []
    try:
        manifests = load_ray_depth_manifests(d)
    except Exception as exc:
        return [Problem(ERROR, "ray_depth.manifest_invalid", str(exc))]

    valid_ray_ids: set[str] = set()
    for rg_id, rg_meta in manifests.ray_grids.items():
        try:
            path = _resolve_safe_path(d, rg_meta.path)
            if not path.exists():
                raise FileNotFoundError(f"missing ray_grid file {rg_meta.path!r}")
            header = read_ray_grid_header(path)
            _check_ray_header_matches_meta(header, rg_meta)
            if check_arrays:
                read_ray_grid_file(path, validate_values=True)
            valid_ray_ids.add(rg_id)
        except Exception as exc:
            problems.append(Problem(ERROR, "ray_grid.invalid", f"ray_grid {rg_id!r}: {exc}"))
            continue

        if base_model is not None:
            if rg_meta.binding.camera_id not in base_model.cameras:
                problems.append(
                    Problem(
                        WARNING,
                        "ray_grid.dangling_camera",
                        f"ray_grid {rg_id!r} references CAMERA_ID {rg_meta.binding.camera_id} "
                        "absent from base model.",
                    )
                )
            else:
                cam = base_model.cameras[rg_meta.binding.camera_id]
                if (
                    rg_meta.pixel_domain.source_width != cam.width
                    or rg_meta.pixel_domain.source_height != cam.height
                ):
                    problems.append(
                        Problem(
                            ERROR,
                            "ray_grid.source_size_mismatch",
                            f"ray_grid {rg_id!r} source size "
                            f"({rg_meta.pixel_domain.source_width}x"
                            f"{rg_meta.pixel_domain.source_height}) != camera {cam.id} "
                            f"({cam.width}x{cam.height}).",
                        )
                    )
            if rg_meta.binding.scope == "image":
                assert rg_meta.binding.image_id is not None
                img = base_model.images.get(rg_meta.binding.image_id)
                if img is None:
                    problems.append(
                        Problem(
                            WARNING,
                            "ray_grid.dangling_image",
                            f"image-scoped ray_grid {rg_id!r} references IMAGE_ID "
                            f"{rg_meta.binding.image_id} absent from base model.",
                        )
                    )
                elif img.camera_id != rg_meta.binding.camera_id:
                    problems.append(
                        Problem(
                            ERROR,
                            "ray_grid.camera_id_mismatch",
                            f"image-scoped ray_grid {rg_id!r} camera_id "
                            f"{rg_meta.binding.camera_id} != model image {img.id} camera_id "
                            f"{img.camera_id}.",
                        )
                    )

    for img_id, dep_meta in manifests.depth_maps.items():
        try:
            path = _resolve_safe_path(d, dep_meta.path)
            if not path.exists():
                raise FileNotFoundError(f"missing depth_map file {dep_meta.path!r}")
            header = read_depth_map_header(path)
            _check_depth_header_matches_meta(header, dep_meta)
            if check_arrays:
                read_depth_map_file(path, validate_values=True)
        except Exception as exc:
            problems.append(Problem(ERROR, "depth_map.invalid", f"depth_map image {img_id}: {exc}"))
            continue

        rg_meta = manifests.ray_grids.get(dep_meta.ray_grid_id)
        if rg_meta is None:
            problems.append(
                Problem(
                    ERROR,
                    "depth_map.missing_ray_grid",
                    f"depth_map image {img_id} references missing ray_grid_id "
                    f"{dep_meta.ray_grid_id!r} (no fallback to COLMAP intrinsics).",
                )
            )
        else:
            if not rg_meta.binding.allows(image_id=dep_meta.image_id, camera_id=dep_meta.camera_id):
                problems.append(
                    Problem(
                        ERROR,
                        "depth_map.ray_grid_binding_mismatch",
                        f"depth_map image {img_id} (camera {dep_meta.camera_id}) violates "
                        f"ray_grid {rg_meta.ray_grid_id!r} binding ({rg_meta.binding}).",
                    )
                )
            if not dep_meta.pixel_domain.matches(rg_meta.pixel_domain):
                problems.append(
                    Problem(
                        ERROR,
                        "depth_map.pixel_domain_mismatch",
                        f"depth_map image {img_id} pixel_domain does not match referenced "
                        f"ray_grid {rg_meta.ray_grid_id!r}.",
                    )
                )

        if base_model is not None:
            img = base_model.images.get(img_id)
            if img is None:
                problems.append(
                    Problem(
                        WARNING,
                        "depth_map.dangling_image",
                        f"depth_map references IMAGE_ID {img_id} absent from base model.",
                    )
                )
            else:
                if img.camera_id != dep_meta.camera_id:
                    problems.append(
                        Problem(
                            ERROR,
                            "depth_map.camera_id_mismatch",
                            f"depth_map image {img_id} declares camera_id {dep_meta.camera_id} "
                            f"!= model image camera_id {img.camera_id}.",
                        )
                    )
                cam = base_model.cameras.get(img.camera_id)
                if cam is not None and (
                    dep_meta.pixel_domain.source_width != cam.width
                    or dep_meta.pixel_domain.source_height != cam.height
                ):
                    problems.append(
                        Problem(
                            ERROR,
                            "depth_map.source_size_mismatch",
                            f"depth_map image {img_id} source size "
                            f"({dep_meta.pixel_domain.source_width}x"
                            f"{dep_meta.pixel_domain.source_height}) != camera {cam.id} "
                            f"({cam.width}x{cam.height}).",
                        )
                    )

    return problems


# --------------------------------------------------------------------------- #
# geometry, conversions & lifting (optional NumPy)
# --------------------------------------------------------------------------- #
def _combined_mask(h: int, w: int, *masks: Any) -> Any:
    np = _require_numpy()
    out = np.ones((h, w), dtype=bool)
    for m in masks:
        if m is not None:
            out &= np.asarray(m, dtype=bool)
    return out


def z_normalized_to_unit_xyz(
    rays_xy: Any,
    *,
    valid_mask: Any | None = None,
) -> tuple[Any, Any]:
    """Convert ``z_normalized`` rays ``(rx, ry)`` (implicit ``rz=1``) to unit 3D vectors."""
    np = _require_numpy()
    arr = np.asarray(rays_xy, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 2:
        raise ValueError(f"z_normalized rays must have shape (H, W, 2), got {arr.shape}")
    h, w = arr.shape[:2]
    valid = _combined_mask(h, w, valid_mask) & np.all(np.isfinite(arr), axis=-1)
    unit = np.zeros((h, w, 3), dtype=np.float64)
    if np.any(valid):
        rx = arr[valid, 0]
        ry = arr[valid, 1]
        inv_norm = 1.0 / np.sqrt(rx * rx + ry * ry + 1.0)
        unit[valid, 0] = rx * inv_norm
        unit[valid, 1] = ry * inv_norm
        unit[valid, 2] = inv_norm
    return unit, valid


def unit_xyz_to_z_normalized(
    directions: Any,
    *,
    valid_mask: Any | None = None,
    direction_z_eps: float = DEFAULT_DIRECTION_Z_EPS,
) -> tuple[Any, Any]:
    """Convert ``unit_xyz`` rays ``(dx, dy, dz)`` to ``z_normalized`` where ``dz > eps``."""
    np = _require_numpy()
    eps = _check_finite_float(direction_z_eps, "direction_z_eps")
    if eps <= 0.0:
        raise ValueError(f"direction_z_eps must be > 0, got {eps}")
    arr = np.asarray(directions, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"unit_xyz directions must have shape (H, W, 3), got {arr.shape}")
    h, w = arr.shape[:2]
    valid = (
        _combined_mask(h, w, valid_mask) & np.all(np.isfinite(arr), axis=-1) & (arr[..., 2] > eps)
    )
    out = np.zeros((h, w, 2), dtype=np.float64)
    if np.any(valid):
        dz = arr[valid, 2]
        out[valid, 0] = arr[valid, 0] / dz
        out[valid, 1] = arr[valid, 1] / dz
    return out, valid


def z_depth_to_ray_distance(
    z_depth: Any,
    ray_grid: RayGrid,
    *,
    valid_mask: Any | None = None,
    direction_z_eps: float = DEFAULT_DIRECTION_Z_EPS,
) -> tuple[Any, Any]:
    """Convert camera-local ``z_depth`` to positive Euclidean ``ray_distance`` along the unit ray.

    - For ``ray_encoding == "z_normalized"``: ``dz = z - oz``, valid iff ``dz > 0``,
      ``t = dz * sqrt(rx² + ry² + 1)``.
    - For ``ray_encoding == "unit_xyz"``: ``t = (z - oz) / d_z``, invalid whenever
      ``|d_z| <= direction_z_eps`` or ``t <= 0`` or non-finite.
    """
    np = _require_numpy()
    eps = _check_finite_float(direction_z_eps, "direction_z_eps")
    if eps <= 0.0:
        raise ValueError(f"direction_z_eps must be > 0, got {eps}")
    z = np.asarray(z_depth, dtype=np.float64)
    h, w = ray_grid.meta.pixel_domain.height, ray_grid.meta.pixel_domain.width
    if z.shape != (h, w):
        raise ValueError(f"z_depth shape {z.shape} != ray_grid {(h, w)}")
    valid = _combined_mask(h, w, ray_grid.valid_mask, valid_mask) & np.isfinite(z)
    rays = np.asarray(ray_grid.rays, dtype=np.float64)
    valid &= np.all(np.isfinite(rays), axis=-1)

    if ray_grid.origins is not None:
        origins = np.asarray(ray_grid.origins, dtype=np.float64)
        valid &= np.all(np.isfinite(origins), axis=-1)
        oz = origins[..., 2]
    else:
        oz = 0.0

    t = np.zeros((h, w), dtype=np.float64)
    if ray_grid.meta.ray_encoding == "z_normalized":
        dz = z - oz
        valid &= np.isfinite(dz) & (dz > 0.0)
        if np.any(valid):
            rx = rays[valid, 0]
            ry = rays[valid, 1]
            t[valid] = dz[valid] * np.sqrt(rx * rx + ry * ry + 1.0)
    elif ray_grid.meta.ray_encoding == "unit_xyz":
        dir_z = rays[..., 2]
        valid &= np.abs(dir_z) > eps
        if np.any(valid):
            cand = (z[valid] - (oz[valid] if ray_grid.origins is not None else 0.0)) / dir_z[valid]
            ok = np.isfinite(cand) & (cand > 0.0)
            valid_idx = np.flatnonzero(valid)
            t_flat = t.ravel()
            v_flat = valid.ravel()
            t_flat[valid_idx[ok]] = cand[ok]
            v_flat[valid_idx[~ok]] = False
    else:  # pragma: no cover - guarded by RayGridMeta
        raise ValueError(f"unsupported ray_encoding {ray_grid.meta.ray_encoding!r}")
    return t, valid


def ray_distance_to_z_depth(
    ray_distance: Any,
    ray_grid: RayGrid,
    *,
    valid_mask: Any | None = None,
) -> tuple[Any, Any]:
    """Convert positive Euclidean ``ray_distance`` along the unit ray to camera-local Z depth."""
    np = _require_numpy()
    t = np.asarray(ray_distance, dtype=np.float64)
    h, w = ray_grid.meta.pixel_domain.height, ray_grid.meta.pixel_domain.width
    if t.shape != (h, w):
        raise ValueError(f"ray_distance shape {t.shape} != ray_grid {(h, w)}")
    valid = _combined_mask(h, w, ray_grid.valid_mask, valid_mask) & np.isfinite(t) & (t > 0.0)
    rays = np.asarray(ray_grid.rays, dtype=np.float64)
    valid &= np.all(np.isfinite(rays), axis=-1)
    if ray_grid.origins is not None:
        origins = np.asarray(ray_grid.origins, dtype=np.float64)
        valid &= np.all(np.isfinite(origins), axis=-1)
        oz = origins[..., 2]
    else:
        oz = None

    z = np.zeros((h, w), dtype=np.float64)
    if np.any(valid):
        if ray_grid.meta.ray_encoding == "z_normalized":
            rx = rays[valid, 0]
            ry = rays[valid, 1]
            dir_z = 1.0 / np.sqrt(rx * rx + ry * ry + 1.0)
        elif ray_grid.meta.ray_encoding == "unit_xyz":
            dir_z = rays[valid, 2]
        else:  # pragma: no cover
            raise ValueError(f"unsupported ray_encoding {ray_grid.meta.ray_encoding!r}")
        z[valid] = (oz[valid] if oz is not None else 0.0) + t[valid] * dir_z
    return z, valid


def depth_map_to_ray_distance(
    depth_map: DepthMap,
    ray_grid: RayGrid,
    *,
    direction_z_eps: float = DEFAULT_DIRECTION_Z_EPS,
) -> tuple[Any, Any]:
    """Return ``(ray_distance, valid)`` honoring ``depth_map.meta.depth_kind``."""
    np = _require_numpy()
    check_ray_depth_compatibility(ray_grid.meta, depth_map.meta)
    if depth_map.meta.depth_kind == "ray_distance":
        vals = np.asarray(depth_map.values, dtype=np.float64)
        h, w = vals.shape
        rays = np.asarray(ray_grid.rays, dtype=np.float64)
        valid = (
            _combined_mask(h, w, ray_grid.valid_mask, depth_map.valid_mask)
            & np.isfinite(vals)
            & (vals > 0.0)
            & np.all(np.isfinite(rays), axis=-1)
        )
        if ray_grid.origins is not None:
            valid &= np.all(np.isfinite(np.asarray(ray_grid.origins, dtype=np.float64)), axis=-1)
        out = np.zeros((h, w), dtype=np.float64)
        out[valid] = vals[valid]
        return out, valid
    return z_depth_to_ray_distance(
        depth_map.values,
        ray_grid,
        valid_mask=depth_map.valid_mask,
        direction_z_eps=direction_z_eps,
    )


def depth_map_to_z_depth(
    depth_map: DepthMap,
    ray_grid: RayGrid,
    *,
    direction_z_eps: float = DEFAULT_DIRECTION_Z_EPS,
) -> tuple[Any, Any]:
    """Return ``(z_depth[H,W] float64, valid[H,W] bool)`` honoring ``depth_map.meta.depth_kind``."""
    np = _require_numpy()
    check_ray_depth_compatibility(ray_grid.meta, depth_map.meta)
    if depth_map.meta.depth_kind == "z_depth":
        # Reuse z_depth_to_ray_distance solely for exact geometric validity (parallel/neg-t check).
        _, valid = z_depth_to_ray_distance(
            depth_map.values,
            ray_grid,
            valid_mask=depth_map.valid_mask,
            direction_z_eps=direction_z_eps,
        )
        vals = np.asarray(depth_map.values, dtype=np.float64)
        out = np.zeros_like(vals, dtype=np.float64)
        out[valid] = vals[valid]
        return out, valid
    return ray_distance_to_z_depth(
        depth_map.values,
        ray_grid,
        valid_mask=depth_map.valid_mask,
    )


def _lift_indexed_pixels(
    depth_map: DepthMap,
    ray_grid: RayGrid,
    rows: Any,
    cols: Any,
    *,
    direction_z_eps: float = DEFAULT_DIRECTION_Z_EPS,
) -> tuple[Any, Any]:
    """Lift ONLY the indexed integer pixels ``(rows, cols)`` to local XYZ (never full-frame)."""
    np = _require_numpy()
    eps = _check_finite_float(direction_z_eps, "direction_z_eps")
    if eps <= 0.0:
        raise ValueError(f"direction_z_eps must be > 0, got {eps}")

    n = len(rows)
    xyz = np.zeros((n, 3), dtype=np.float64)
    if n == 0:
        return xyz, np.zeros(0, dtype=bool)

    r_vals = np.asarray(ray_grid.rays[rows, cols], dtype=np.float64)
    d_vals = np.asarray(depth_map.values[rows, cols], dtype=np.float64)
    valid = np.all(np.isfinite(r_vals), axis=-1) & np.isfinite(d_vals)
    if ray_grid.valid_mask is not None:
        valid &= np.asarray(ray_grid.valid_mask[rows, cols], dtype=bool)
    if depth_map.valid_mask is not None:
        valid &= np.asarray(depth_map.valid_mask[rows, cols], dtype=bool)

    if ray_grid.origins is not None:
        o_vals = np.asarray(ray_grid.origins[rows, cols], dtype=np.float64)
        valid &= np.all(np.isfinite(o_vals), axis=-1)
    else:
        o_vals = None

    enc = ray_grid.meta.ray_encoding
    kind = depth_map.meta.depth_kind

    if enc == "z_normalized" and kind == "z_depth":
        oz = o_vals[:, 2] if o_vals is not None else 0.0
        dz = d_vals - oz
        valid &= np.isfinite(dz) & (dz > 0.0)
        if np.any(valid):
            rx = r_vals[valid, 0]
            ry = r_vals[valid, 1]
            dz_v = dz[valid]
            if o_vals is not None:
                xyz[valid, 0] = o_vals[valid, 0] + dz_v * rx
                xyz[valid, 1] = o_vals[valid, 1] + dz_v * ry
                xyz[valid, 2] = d_vals[valid]
            else:
                xyz[valid, 0] = dz_v * rx
                xyz[valid, 1] = dz_v * ry
                xyz[valid, 2] = d_vals[valid]
    elif enc == "z_normalized" and kind == "ray_distance":
        valid &= d_vals > 0.0
        if np.any(valid):
            rx = r_vals[valid, 0]
            ry = r_vals[valid, 1]
            inv_norm = 1.0 / np.sqrt(rx * rx + ry * ry + 1.0)
            scale = d_vals[valid] * inv_norm
            if o_vals is not None:
                xyz[valid, 0] = o_vals[valid, 0] + scale * rx
                xyz[valid, 1] = o_vals[valid, 1] + scale * ry
                xyz[valid, 2] = o_vals[valid, 2] + scale
            else:
                xyz[valid, 0] = scale * rx
                xyz[valid, 1] = scale * ry
                xyz[valid, 2] = scale
    elif enc == "unit_xyz" and kind == "ray_distance":
        valid &= d_vals > 0.0
        if np.any(valid):
            t_v = d_vals[valid, None]
            if o_vals is not None:
                xyz[valid] = o_vals[valid] + t_v * r_vals[valid]
            else:
                xyz[valid] = t_v * r_vals[valid]
    elif enc == "unit_xyz" and kind == "z_depth":
        dir_z = r_vals[:, 2]
        valid &= np.abs(dir_z) > eps
        if np.any(valid):
            idx = np.flatnonzero(valid)
            oz_v = o_vals[idx, 2] if o_vals is not None else 0.0
            t_cand = (d_vals[idx] - oz_v) / dir_z[idx]
            ok = np.isfinite(t_cand) & (t_cand > 0.0)
            good = idx[ok]
            valid[idx[~ok]] = False
            if good.size:
                t_g = t_cand[ok, None]
                if o_vals is not None:
                    xyz[good] = o_vals[good] + t_g * r_vals[good]
                else:
                    xyz[good] = t_g * r_vals[good]
    else:  # pragma: no cover
        raise ValueError(f"unsupported combination ({enc!r}, {kind!r})")

    return xyz, valid


def lift_depth_to_local_xyz(
    depth_map: DepthMap,
    ray_grid: RayGrid,
    *,
    direction_z_eps: float = DEFAULT_DIRECTION_Z_EPS,
) -> tuple[Any, Any]:
    """Reconstruct dense camera-local XYZ ``(H, W, 3)`` on demand from ray_grid + depth_map."""
    np = _require_numpy()
    check_ray_depth_compatibility(ray_grid.meta, depth_map.meta)
    h, w = depth_map.meta.pixel_domain.height, depth_map.meta.pixel_domain.width
    rows, cols = np.indices((h, w))
    xyz_flat, valid_flat = _lift_indexed_pixels(
        depth_map,
        ray_grid,
        rows.ravel(),
        cols.ravel(),
        direction_z_eps=direction_z_eps,
    )
    return xyz_flat.reshape(h, w, 3), valid_flat.reshape(h, w)


def lift_pixels_local_xyz(
    depth_map: DepthMap,
    ray_grid: RayGrid,
    uv: Any,
    *,
    coord_space: str | None = None,
    direction_z_eps: float = DEFAULT_DIRECTION_Z_EPS,
) -> tuple[Any, Any]:
    """Lift continuous 2D query points via **integer-4-neighbor XYZ first, then bilinear**.

    Never materializes the full ``(H, W, 3)`` XYZ map: only the active integer corners of
    each queried point are reconstructed using the exact ``(ray_encoding, depth_kind)``
    equation, then bilinearly interpolated in XYZ space to preserve original lift semantics.

    Parameters
    ----------
    uv:
        Shape ``(N, 2)`` (or ``(2,)``) array of ``(x, y)`` query coordinates.
    coord_space:
        One of ``"integer_center"`` (OpenCV integer pixel centers), ``"colmap_half_pixel"``
        (``x_colmap = x_opencv + 0.5``), ``"source_colmap"``, or ``"source_integer_center"``.
        Defaults to ``depth_map.meta.pixel_domain.pixel_convention``.
    """
    np = _require_numpy()
    check_ray_depth_compatibility(ray_grid.meta, depth_map.meta)
    pts = np.asarray(uv, dtype=np.float64)
    single = pts.ndim == 1
    if single:
        if pts.shape != (2,):
            raise ValueError(f"single uv query must have shape (2,), got {pts.shape}")
        pts = pts[None, :]
    elif pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"uv must have shape (N, 2) or (2,), got {pts.shape}")

    n = pts.shape[0]
    out_xyz = np.zeros((n, 3), dtype=np.float64)
    out_valid = np.zeros(n, dtype=bool)
    if n == 0:
        return (out_xyz[0], bool(out_valid[0])) if single else (out_xyz, out_valid)

    gx, gy = depth_map.meta.pixel_domain.query_to_grid_index(
        pts[:, 0], pts[:, 1], coord_space=coord_space
    )
    h, w = depth_map.meta.pixel_domain.height, depth_map.meta.pixel_domain.width
    in_bounds = (
        np.isfinite(gx)
        & np.isfinite(gy)
        & (gx >= 0.0)
        & (gx <= float(w - 1))
        & (gy >= 0.0)
        & (gy <= float(h - 1))
    )
    if not np.any(in_bounds):
        return (out_xyz[0], bool(out_valid[0])) if single else (out_xyz, out_valid)

    idx = np.flatnonzero(in_bounds)
    gx_i = gx[idx]
    gy_i = gy[idx]
    u0 = np.floor(gx_i).astype(np.int64)
    v0 = np.floor(gy_i).astype(np.int64)
    a = gx_i - u0
    b = gy_i - v0
    # When a == 0 (exact integer col or right border W-1), keep u1 == u0 so zero-weight
    # out-of-bounds or invalid neighbor pixels do not invalidate exact grid queries.
    u1 = np.where(a > 0.0, u0 + 1, u0)
    v1 = np.where(b > 0.0, v0 + 1, v0)

    p00, ok00 = _lift_indexed_pixels(depth_map, ray_grid, v0, u0, direction_z_eps=direction_z_eps)
    p01, ok01 = _lift_indexed_pixels(depth_map, ray_grid, v0, u1, direction_z_eps=direction_z_eps)
    p10, ok10 = _lift_indexed_pixels(depth_map, ray_grid, v1, u0, direction_z_eps=direction_z_eps)
    p11, ok11 = _lift_indexed_pixels(depth_map, ray_grid, v1, u1, direction_z_eps=direction_z_eps)

    ok = ok00 & ok01 & ok10 & ok11
    if np.any(ok):
        w00 = ((1.0 - a[ok]) * (1.0 - b[ok]))[:, None]
        w01 = (a[ok] * (1.0 - b[ok]))[:, None]
        w10 = ((1.0 - a[ok]) * b[ok])[:, None]
        w11 = (a[ok] * b[ok])[:, None]
        out_xyz[idx[ok]] = w00 * p00[ok] + w01 * p01[ok] + w10 * p10[ok] + w11 * p11[ok]
        out_valid[idx[ok]] = True

    if single:
        return out_xyz[0], bool(out_valid[0])
    return out_xyz, out_valid


def qvec_to_rotmat(qvec: Any) -> Any:
    """Convert COLMAP Hamilton quaternion ``[qw, qx, qy, qz]`` to 3×3 world-to-camera ``R``."""
    np = _require_numpy()
    q = np.asarray(qvec, dtype=np.float64)
    if q.shape != (4,) or not np.all(np.isfinite(q)):
        raise ValueError(f"qvec must be a finite length-4 quaternion, got {qvec!r}")
    norm = float(np.linalg.norm(q))
    if norm <= 0.0:
        raise ValueError("qvec must have non-zero norm")
    qw, qx, qy, qz = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def local_xyz_to_world_xyz(local_xyz: Any, qvec: Any, tvec: Any) -> Any:
    """Transform camera-local XYZ to world XYZ via COLMAP pose ``p_world = R^T (p_cam - t)``."""
    np = _require_numpy()
    pts = np.asarray(local_xyz, dtype=np.float64)
    if pts.shape[-1] != 3:
        raise ValueError(f"local_xyz last axis must have length 3, got {pts.shape}")
    t = np.asarray(tvec, dtype=np.float64)
    if t.shape != (3,) or not np.all(np.isfinite(t)):
        raise ValueError(f"tvec must be a finite length-3 vector, got {tvec!r}")
    rot = qvec_to_rotmat(qvec)
    return (pts - t) @ rot


def lift_depth_to_world_xyz(
    depth_map: DepthMap,
    ray_grid: RayGrid,
    image: Image,
    *,
    direction_z_eps: float = DEFAULT_DIRECTION_Z_EPS,
) -> tuple[Any, Any]:
    """Lift dense ``depth_map`` + ``ray_grid`` into COLMAP world coordinates for ``image``."""
    if image.id != depth_map.meta.image_id or image.camera_id != depth_map.meta.camera_id:
        raise ValueError(
            f"image identity (id={image.id}, cam={image.camera_id}) != "
            f"depth_map (id={depth_map.meta.image_id}, cam={depth_map.meta.camera_id})"
        )
    local_xyz, valid = lift_depth_to_local_xyz(depth_map, ray_grid, direction_z_eps=direction_z_eps)
    world_xyz = local_xyz_to_world_xyz(local_xyz, image.qvec, image.tvec)
    world_xyz[~valid] = 0.0
    return world_xyz, valid


def lift_pixels_world_xyz(
    depth_map: DepthMap,
    ray_grid: RayGrid,
    image: Image,
    uv: Any,
    *,
    coord_space: str | None = None,
    direction_z_eps: float = DEFAULT_DIRECTION_Z_EPS,
) -> tuple[Any, Any]:
    """Lift continuous 2D query points to COLMAP world XYZ via integer-grid XYZ then bilinear."""
    if image.id != depth_map.meta.image_id or image.camera_id != depth_map.meta.camera_id:
        raise ValueError(
            f"image identity (id={image.id}, cam={image.camera_id}) != "
            f"depth_map (id={depth_map.meta.image_id}, cam={depth_map.meta.camera_id})"
        )
    local_xyz, valid = lift_pixels_local_xyz(
        depth_map, ray_grid, uv, coord_space=coord_space, direction_z_eps=direction_z_eps
    )
    if local_xyz.ndim == 1:
        if not valid:
            return local_xyz, False
        return local_xyz_to_world_xyz(local_xyz, image.qvec, image.tvec), True
    world_xyz = local_xyz_to_world_xyz(local_xyz, image.qvec, image.tvec)
    world_xyz[~valid] = 0.0
    return world_xyz, valid


def local_xyz_to_ray_depth(
    local_xyz: Any,
    *,
    ray_encoding: str = "z_normalized",
    depth_kind: str | None = None,
    valid_mask: Any | None = None,
    origins: Any | None = None,
    require_positive_z: bool = True,
    min_z: float = 0.0,
    min_range: float = 1e-6,
    dtype: str = "float32",
) -> tuple[Any, Any, Any, Any | None]:
    """Decompose camera-local XYZ ``(H, W, 3)`` into ``(rays, depth, valid_mask, origins_out)``.

    Defaults to Pi4-native ``ray_encoding="z_normalized"`` + ``depth_kind="z_depth"``
    (``rx = (X - ox) / (Z - oz)``, ``ry = (Y - oy) / (Z - oz)``, ``depth = Z``, 12 B/px at
    float32). Pass ``ray_encoding="unit_xyz"`` for general 3D unit rays + ``ray_distance``
    (16 B/px at float32). All intermediates run in float64 before casting to ``dtype``.
    """
    np = _require_numpy()
    if ray_encoding not in RAY_ENCODINGS:
        raise ValueError(f"ray_encoding must be one of {RAY_ENCODINGS}, got {ray_encoding!r}")
    if depth_kind is None:
        depth_kind = "z_depth" if ray_encoding == "z_normalized" else "ray_distance"
    if depth_kind not in DEPTH_KINDS:
        raise ValueError(f"depth_kind must be one of {DEPTH_KINDS}, got {depth_kind!r}")
    if dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"dtype must be one of {SUPPORTED_DTYPES}, got {dtype!r}")
    min_z_f = _check_finite_float(min_z, "min_z")
    min_r_f = _check_finite_float(min_range, "min_range")
    if min_r_f < 0.0:
        raise ValueError(f"min_range must be >= 0, got {min_r_f}")

    xyz = np.asarray(local_xyz, dtype=np.float64)
    if xyz.ndim != 3 or xyz.shape[2] != 3 or xyz.shape[0] == 0 or xyz.shape[1] == 0:
        raise ValueError(f"local_xyz must have non-empty shape (H, W, 3), got {xyz.shape}")
    h, w = xyz.shape[:2]

    valid = _combined_mask(h, w, valid_mask) & np.all(np.isfinite(xyz), axis=-1)
    if origins is not None:
        orig = np.asarray(origins, dtype=np.float64)
        if orig.shape != (h, w, 3):
            raise ValueError(f"origins must have shape {(h, w, 3)}, got {orig.shape}")
        valid &= np.all(np.isfinite(orig), axis=-1)
        delta = xyz - orig
    else:
        orig = None
        delta = xyz

    rng = np.linalg.norm(delta, axis=-1)
    valid &= np.isfinite(rng) & (rng > min_r_f)

    if require_positive_z:
        valid &= (xyz[..., 2] > min_z_f) & (delta[..., 2] > 0.0)
    elif ray_encoding == "z_normalized":
        valid &= delta[..., 2] > 0.0

    np_dtype = np.dtype(_DTYPE_LE_STR[dtype])
    channels = _RAY_ENC_CHANNELS[ray_encoding]
    rays_out = np.zeros((h, w, channels), dtype=np_dtype)
    depth_out = np.zeros((h, w), dtype=np_dtype)

    if np.any(valid):
        if ray_encoding == "z_normalized":
            dz = delta[valid, 2]
            rays_f64 = np.stack([delta[valid, 0] / dz, delta[valid, 1] / dz], axis=-1)
            rays_out[valid] = rays_f64.astype(np_dtype)
        else:
            dirs_f64 = delta[valid] / rng[valid, None]
            rays_out[valid] = dirs_f64.astype(np_dtype)

        if depth_kind == "z_depth":
            depth_out[valid] = xyz[valid, 2].astype(np_dtype)
        else:
            depth_out[valid] = rng[valid].astype(np_dtype)

        # Guard against float32 underflow turning a tiny positive ray_distance/z into 0 or Inf.
        cast_ok = np.all(np.isfinite(rays_out[valid]), axis=-1) & np.isfinite(depth_out[valid])
        if depth_kind == "ray_distance":
            cast_ok &= depth_out[valid] > 0.0
        elif ray_encoding == "z_normalized":
            oz_cast = orig[valid, 2].astype(np_dtype) if orig is not None else 0.0
            cast_ok &= (depth_out[valid] - oz_cast) > 0.0
        if not np.all(cast_ok):
            idx = np.flatnonzero(valid)
            bad = idx[~cast_ok]
            valid.ravel()[bad] = False
            rays_out.reshape(-1, channels)[bad] = 0.0
            depth_out.ravel()[bad] = 0.0

    origins_out = None
    if orig is not None:
        origins_out = np.zeros((h, w, 3), dtype=np_dtype)
        origins_out[valid] = orig[valid].astype(np_dtype)

    return rays_out, depth_out, valid, origins_out
