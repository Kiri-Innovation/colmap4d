"""Core data models for ``colmap4d.v2`` (zero-dependency stdlib dataclasses)."""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field
from typing import Any

from colmap4d.colmap_io import _MODEL_NAME_TO_ID, _MODEL_NUM_PARAMS
from colmap4d.ray_depth import _validate_ray_grid_id, _validate_relpath
from colmap4d.v2.registry import (
    FieldRegistry,
    _is_trusted_decode,
    active_field_registry,
)

FORMAT_NAME = "colmap4d.v2"
FORMAT_VERSION = 2
TIME_UNIT = "ns"
DEFAULT_LENGTH_UNIT = "colmap_scene"
CAMERA_INTRINSICS_KINDS = ("parametric", "ray_grid")

UINT32_MAX = (1 << 32) - 1
UINT64_MAX = (1 << 64) - 1
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1
INVALID_POINT3D_ID = UINT64_MAX


class FormatMismatchError(ValueError):
    """Raised when a v2 reader encounters a legacy COLMAP/v1 or non-v2 directory/file."""


class LegacyDirectoryOverwriteError(ValueError):
    """Raised when a v2 writer refuses to overwrite a legacy COLMAP or colmap4d v1 directory."""


def _is_bool_like(v: Any) -> bool:
    return isinstance(v, bool) or type(v).__name__ == "bool_"


def check_uint32(value: Any, name: str) -> int:
    if _is_bool_like(value) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name}: expected uint32 integer, got {type(value).__name__}")
    ival = int(value)
    if ival < 0 or ival > UINT32_MAX:
        raise ValueError(f"{name}: out of uint32 range [0, {UINT32_MAX}]: {ival}")
    return ival


def check_uint64(value: Any, name: str) -> int:
    if _is_bool_like(value) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name}: expected uint64 integer, got {type(value).__name__}")
    ival = int(value)
    if ival < 0 or ival > UINT64_MAX:
        raise ValueError(f"{name}: out of uint64 range [0, {UINT64_MAX}]: {ival}")
    return ival


def check_optional_int64_ns(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if _is_bool_like(value) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name}: expected signed int64 ns or None, got {type(value).__name__}")
    ival = int(value)
    if ival < INT64_MIN or ival > INT64_MAX:
        raise ValueError(f"{name}: out of int64 range [{INT64_MIN}, {INT64_MAX}]: {ival}")
    return ival


def check_finite_float(value: Any, name: str) -> float:
    if _is_bool_like(value) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name}: expected finite float, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name}: must be finite, got {value!r}")
    return fval


def check_optional_nonempty_str(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name}: expected non-empty string or None, got {value!r}")
    return value


def check_positive_finite_float_or_none(value: Any, name: str) -> float | None:
    if value is None:
        return None
    fval = check_finite_float(value, name)
    if fval <= 0.0:
        raise ValueError(f"{name}: must be > 0, got {value!r}")
    return fval


def _validate_unit_qvec(qvec: Any, name: str) -> tuple[float, float, float, float]:
    try:
        vals = tuple(check_finite_float(v, f"{name}[{i}]") for i, v in enumerate(qvec))
    except TypeError as exc:
        raise ValueError(f"{name}: expected length-4 quaternion sequence") from exc
    if len(vals) != 4:
        raise ValueError(f"{name}: expected 4 elements [qw, qx, qy, qz], got {len(vals)}")
    norm = math.sqrt(sum(v * v for v in vals))
    if not math.isfinite(norm) or abs(norm - 1.0) > 1e-3:
        raise ValueError(f"{name}: quaternion must be unit length (norm={norm})")
    return vals


def _validate_vec3(vec: Any, name: str) -> tuple[float, float, float]:
    try:
        vals = tuple(check_finite_float(v, f"{name}[{i}]") for i, v in enumerate(vec))
    except TypeError as exc:
        raise ValueError(f"{name}: expected length-3 float sequence") from exc
    if len(vals) != 3:
        raise ValueError(f"{name}: expected 3 elements, got {len(vals)}")
    return vals


def _validate_rgb(rgb: Any, name: str) -> tuple[int, int, int]:
    try:
        raw = list(rgb)
    except TypeError as exc:
        raise ValueError(f"{name}: expected length-3 uint8 RGB sequence") from exc
    if len(raw) != 3:
        raise ValueError(f"{name}: expected 3 elements, got {len(raw)}")
    out: list[int] = []
    for i, c in enumerate(raw):
        if _is_bool_like(c) or not isinstance(c, numbers.Integral):
            raise ValueError(f"{name}[{i}]: expected int in [0, 255], got {type(c).__name__}")
        iv = int(c)
        if iv < 0 or iv > 255:
            raise ValueError(f"{name}[{i}]: out of uint8 range [0, 255]: {iv}")
        out.append(iv)
    return (out[0], out[1], out[2])


@dataclass
class SensorV2:
    """Native ``colmap4d.v2`` physical sensor / camera-position identity record.

    Represents physical sensor identity ONLY — NOT a COLMAP Rig, NOT intrinsics/extrinsics,
    and does NOT imply rigidity, synchronization, or shared intrinsics across frames.
    ``name`` is an optional display/source alias (may be duplicated; never a merge key).
    """

    sensor_id: int
    name: str | None = None
    extensions: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.sensor_id = check_uint32(self.sensor_id, "sensor.sensor_id")
        if self.name is not None:
            if not isinstance(self.name, str) or "\x00" in self.name or not self.name.strip():
                raise ValueError(
                    f"sensor {self.sensor_id}: name must be None or non-empty non-whitespace "
                    f"UTF-8 string without NUL, got {self.name!r}"
                )
            if len(self.name.encode("utf-8")) > 0xFFFF:
                raise ValueError(
                    f"sensor {self.sensor_id}: name UTF-8 byte length exceeds uint16 max (65535)"
                )
        if not _is_trusted_decode():
            self.extensions = active_field_registry().validate_extensions_dict(
                "sensors", self.extensions
            )

    def revalidate(self, registry: FieldRegistry | None = None) -> None:
        """Re-check all field invariants (catches post-construction in-place mutations)."""
        reg = active_field_registry() if registry is None else registry
        check_uint32(self.sensor_id, "sensor.sensor_id")
        if self.name is not None:
            if not isinstance(self.name, str) or "\x00" in self.name or not self.name.strip():
                raise ValueError(
                    f"sensor {self.sensor_id}: name must be None or non-empty non-whitespace "
                    f"UTF-8 string without NUL, got {self.name!r}"
                )
            if len(self.name.encode("utf-8")) > 0xFFFF:
                raise ValueError(
                    f"sensor {self.sensor_id}: name UTF-8 byte length exceeds uint16 max (65535)"
                )
        reg.validate_extensions_dict("sensors", self.extensions)


@dataclass
class CameraV2:
    """Native ``colmap4d.v2`` camera record (parametric COLMAP model OR explicit ``ray_grid``)."""

    camera_id: int
    width: int
    height: int
    intrinsics_kind: str = "parametric"  # "parametric" | "ray_grid"
    model: str = "PINHOLE"
    params: tuple[float, ...] = ()
    ray_grid_id: str | None = None
    extensions: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.camera_id = check_uint32(self.camera_id, "camera.camera_id")
        self.width = check_uint32(self.width, "camera.width")
        self.height = check_uint32(self.height, "camera.height")
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"camera {self.camera_id}: width and height must be > 0")
        if self.intrinsics_kind not in CAMERA_INTRINSICS_KINDS:
            raise ValueError(
                f"camera {self.camera_id}: intrinsics_kind must be one of "
                f"{CAMERA_INTRINSICS_KINDS}, got {self.intrinsics_kind!r}"
            )
        if self.intrinsics_kind == "parametric":
            if self.ray_grid_id is not None:
                raise ValueError(
                    f"camera {self.camera_id}: parametric camera must have ray_grid_id=None"
                )
            if not isinstance(self.model, str) or self.model not in _MODEL_NAME_TO_ID:
                raise ValueError(
                    f"camera {self.camera_id}: unsupported parametric COLMAP model {self.model!r}"
                )
            expected_n = _MODEL_NUM_PARAMS[_MODEL_NAME_TO_ID[self.model]]
            params_t = tuple(
                check_finite_float(p, f"camera.params[{i}]") for i, p in enumerate(self.params)
            )
            if len(params_t) != expected_n:
                raise ValueError(
                    f"camera {self.camera_id} ({self.model}): expected {expected_n} params, "
                    f"got {len(params_t)}"
                )
            self.params = params_t
        else:
            if self.ray_grid_id is None:
                raise ValueError(
                    f"camera {self.camera_id}: ray_grid camera requires explicit ray_grid_id"
                )
            _validate_ray_grid_id(self.ray_grid_id)
            if self.params:
                raise ValueError(f"camera {self.camera_id}: ray_grid camera must have empty params")
            self.model = "RAY_GRID"
            self.params = ()

        if not _is_trusted_decode():
            self.extensions = active_field_registry().validate_extensions_dict(
                "cameras", self.extensions
            )

    def revalidate(self, registry: FieldRegistry | None = None) -> None:
        """Re-check all field invariants (catches post-construction in-place mutations)."""
        reg = active_field_registry() if registry is None else registry
        self.camera_id = check_uint32(self.camera_id, "camera.camera_id")
        self.width = check_uint32(self.width, "camera.width")
        self.height = check_uint32(self.height, "camera.height")
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"camera {self.camera_id}: width and height must be > 0")
        if self.intrinsics_kind not in CAMERA_INTRINSICS_KINDS:
            raise ValueError(
                f"camera {self.camera_id}: intrinsics_kind must be one of "
                f"{CAMERA_INTRINSICS_KINDS}, got {self.intrinsics_kind!r}"
            )
        if self.intrinsics_kind == "parametric":
            if self.ray_grid_id is not None:
                raise ValueError(
                    f"camera {self.camera_id}: parametric camera must have ray_grid_id=None"
                )
            if not isinstance(self.model, str) or self.model not in _MODEL_NAME_TO_ID:
                raise ValueError(
                    f"camera {self.camera_id}: unsupported parametric COLMAP model {self.model!r}"
                )
            expected_n = _MODEL_NUM_PARAMS[_MODEL_NAME_TO_ID[self.model]]
            params_t = tuple(
                check_finite_float(p, f"camera.params[{i}]") for i, p in enumerate(self.params)
            )
            if len(params_t) != expected_n:
                raise ValueError(
                    f"camera {self.camera_id} ({self.model}): expected {expected_n} params, "
                    f"got {len(params_t)}"
                )
        else:
            if self.ray_grid_id is None:
                raise ValueError(
                    f"camera {self.camera_id}: ray_grid camera requires explicit ray_grid_id"
                )
            _validate_ray_grid_id(self.ray_grid_id)
            if self.params:
                raise ValueError(f"camera {self.camera_id}: ray_grid camera must have empty params")
            if self.model != "RAY_GRID":
                raise ValueError(
                    f"camera {self.camera_id}: ray_grid camera must have model='RAY_GRID', "
                    f"got {self.model!r}"
                )
        reg.validate_extensions_dict("cameras", self.extensions)


@dataclass
class Point2DV2:
    """One sub-pixel 2D keypoint on an ``ImageV2`` (COLMAP half-pixel coordinates)."""

    x: float
    y: float
    point3d_id: int | None = None

    def __post_init__(self) -> None:
        self.x = check_finite_float(self.x, "point2d.x")
        self.y = check_finite_float(self.y, "point2d.y")
        if self.point3d_id is not None:
            pid = check_uint64(self.point3d_id, "point2d.point3d_id")
            if pid == INVALID_POINT3D_ID:
                raise ValueError("point2d.point3d_id cannot equal sentinel 2^64-1")
            self.point3d_id = pid

    def revalidate(self) -> None:
        check_finite_float(self.x, "point2d.x")
        check_finite_float(self.y, "point2d.y")
        if self.point3d_id is not None:
            pid = check_uint64(self.point3d_id, "point2d.point3d_id")
            if pid == INVALID_POINT3D_ID:
                raise ValueError("point2d.point3d_id cannot equal sentinel 2^64-1")


@dataclass
class ImageV2:
    """Native ``colmap4d.v2`` image observation (supports unregistered images & missing pose)."""

    image_id: int
    camera_id: int
    name: str
    registered: bool = True
    qvec: tuple[float, float, float, float] | None = None
    tvec: tuple[float, float, float] | None = None
    time_ns: int | None = None
    points2D: list[Point2DV2] = field(default_factory=list)
    point_map_id: int | None = None
    ray_grid_id: str | None = None
    extensions: dict[str, Any] = field(default_factory=dict)
    sensor_id: int | None = None

    def __post_init__(self) -> None:
        self.image_id = check_uint32(self.image_id, "image.image_id")
        self.camera_id = check_uint32(self.camera_id, "image.camera_id")
        if not isinstance(self.name, str) or not self.name or "\x00" in self.name:
            raise ValueError(f"image {self.image_id}: name must be a non-empty string without NUL")
        if not isinstance(self.registered, bool):
            raise ValueError(f"image {self.image_id}: registered must be bool")
        if (self.qvec is None) != (self.tvec is None):
            raise ValueError(
                f"image {self.image_id}: qvec and tvec must either both be set or both be None"
            )
        if self.qvec is not None and self.tvec is not None:
            self.qvec = _validate_unit_qvec(self.qvec, f"image[{self.image_id}].qvec")
            self.tvec = _validate_vec3(self.tvec, f"image[{self.image_id}].tvec")
        elif self.registered:
            raise ValueError(
                f"image {self.image_id}: registered=True requires pose (qvec and tvec); "
                "set registered=False for an unregistered image without pose"
            )
        self.time_ns = check_optional_int64_ns(self.time_ns, f"image[{self.image_id}].time_ns")
        if self.point_map_id is not None:
            self.point_map_id = check_uint32(
                self.point_map_id, f"image[{self.image_id}].point_map_id"
            )
        if self.ray_grid_id is not None:
            _validate_ray_grid_id(self.ray_grid_id)
        if self.sensor_id is not None:
            self.sensor_id = check_uint32(self.sensor_id, f"image[{self.image_id}].sensor_id")
        norm_p2d: list[Point2DV2] = []
        for idx, pt in enumerate(self.points2D):
            if not isinstance(pt, Point2DV2):
                raise ValueError(f"image {self.image_id}: points2D[{idx}] must be Point2DV2")
            norm_p2d.append(pt)
        self.points2D = norm_p2d
        if not _is_trusted_decode():
            self.extensions = active_field_registry().validate_extensions_dict(
                "images", self.extensions
            )

    def revalidate(self, registry: FieldRegistry | None = None) -> None:
        """Re-check all field invariants (catches post-construction in-place mutations)."""
        reg = active_field_registry() if registry is None else registry
        check_uint32(self.image_id, "image.image_id")
        check_uint32(self.camera_id, "image.camera_id")
        if not isinstance(self.name, str) or not self.name or "\x00" in self.name:
            raise ValueError(f"image {self.image_id}: name must be a non-empty string without NUL")
        if not isinstance(self.registered, bool):
            raise ValueError(f"image {self.image_id}: registered must be bool")
        if (self.qvec is None) != (self.tvec is None):
            raise ValueError(
                f"image {self.image_id}: qvec and tvec must either both be set or both be None"
            )
        if self.qvec is not None and self.tvec is not None:
            _validate_unit_qvec(self.qvec, f"image[{self.image_id}].qvec")
            _validate_vec3(self.tvec, f"image[{self.image_id}].tvec")
        elif self.registered:
            raise ValueError(
                f"image {self.image_id}: registered=True requires pose (qvec and tvec); "
                "set registered=False for an unregistered image without pose"
            )
        check_optional_int64_ns(self.time_ns, f"image[{self.image_id}].time_ns")
        if self.point_map_id is not None:
            check_uint32(self.point_map_id, f"image[{self.image_id}].point_map_id")
        if self.ray_grid_id is not None:
            _validate_ray_grid_id(self.ray_grid_id)
        if self.sensor_id is not None:
            check_uint32(self.sensor_id, f"image[{self.image_id}].sensor_id")
        if not isinstance(self.points2D, list):
            raise ValueError(f"image {self.image_id}: points2D must be a list")
        for idx, pt in enumerate(self.points2D):
            if not isinstance(pt, Point2DV2):
                raise ValueError(f"image {self.image_id}: points2D[{idx}] must be Point2DV2")
            pt.revalidate()
        reg.validate_extensions_dict("images", self.extensions)

    @property
    def has_pose(self) -> bool:
        return self.qvec is not None and self.tvec is not None


@dataclass(frozen=True)
class ObservationRef:
    """One 2D observation link ``(image_id, point2d_idx)`` on a ``Point3DV2``."""

    image_id: int
    point2d_idx: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "image_id", check_uint32(self.image_id, "obs.image_id"))
        object.__setattr__(self, "point2d_idx", check_uint32(self.point2d_idx, "obs.point2d_idx"))


@dataclass
class Point3DV2:
    """Native ``colmap4d.v2`` independent 3D spacetime point (``XYZ``, ``RGB``, ``time_ns``).

    May have zero 2D observations (e.g. occluded / lifted points). ``track_id`` is nullable.
    """

    point3d_id: int
    xyz: tuple[float, float, float]
    rgb: tuple[int, int, int] = (0, 0, 0)
    error: float = 0.0
    time_ns: int | None = None
    track_id: int | None = None
    observations: list[ObservationRef] = field(default_factory=list)
    extensions: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        pid = check_uint64(self.point3d_id, "point3D.point3d_id")
        if pid == INVALID_POINT3D_ID:
            raise ValueError("point3D.point3d_id cannot equal sentinel 2^64-1")
        self.point3d_id = pid
        self.xyz = _validate_vec3(self.xyz, f"point3D[{pid}].xyz")
        self.rgb = _validate_rgb(self.rgb, f"point3D[{pid}].rgb")
        self.error = check_finite_float(self.error, f"point3D[{pid}].error")
        if self.error < 0.0:
            raise ValueError(f"point3D[{pid}].error must be >= 0, got {self.error}")
        self.time_ns = check_optional_int64_ns(self.time_ns, f"point3D[{pid}].time_ns")
        if self.track_id is not None:
            self.track_id = check_uint64(self.track_id, f"point3D[{pid}].track_id")
        norm_obs: list[ObservationRef] = []
        for i, ref in enumerate(self.observations):
            if not isinstance(ref, ObservationRef):
                raise ValueError(f"point3D[{pid}].observations[{i}] must be ObservationRef")
            norm_obs.append(ref)
        self.observations = norm_obs
        if not _is_trusted_decode():
            self.extensions = active_field_registry().validate_extensions_dict(
                "points3D", self.extensions
            )

    def revalidate(self, registry: FieldRegistry | None = None) -> None:
        """Re-check all field invariants (catches post-construction in-place mutations)."""
        reg = active_field_registry() if registry is None else registry
        pid = check_uint64(self.point3d_id, "point3D.point3d_id")
        if pid == INVALID_POINT3D_ID:
            raise ValueError("point3D.point3d_id cannot equal sentinel 2^64-1")
        _validate_vec3(self.xyz, f"point3D[{pid}].xyz")
        _validate_rgb(self.rgb, f"point3D[{pid}].rgb")
        err = check_finite_float(self.error, f"point3D[{pid}].error")
        if err < 0.0:
            raise ValueError(f"point3D[{pid}].error must be >= 0, got {err}")
        check_optional_int64_ns(self.time_ns, f"point3D[{pid}].time_ns")
        if self.track_id is not None:
            check_uint64(self.track_id, f"point3D[{pid}].track_id")
        if not isinstance(self.observations, list):
            raise ValueError(f"point3D[{pid}].observations must be a list")
        for i, ref in enumerate(self.observations):
            if not isinstance(ref, ObservationRef):
                raise ValueError(f"point3D[{pid}].observations[{i}] must be ObservationRef")
            check_uint32(ref.image_id, f"point3D[{pid}].observations[{i}].image_id")
            check_uint32(ref.point2d_idx, f"point3D[{pid}].observations[{i}].point2d_idx")
        reg.validate_extensions_dict("points3D", self.extensions)


@dataclass
class TrackV2:
    """Native ``colmap4d.v2`` 3D trajectory record (``point3d_ids`` in non-decreasing time).

    Allows equal timestamps and temporal gaps (occlusions retain identity with absent samples).
    Does NOT store query source or per-point continuous confidence.
    """

    track_id: int
    point3d_ids: list[int] = field(default_factory=list)
    extensions: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.track_id = check_uint64(self.track_id, "track.track_id")
        norm_pids: list[int] = []
        seen: set[int] = set()
        for i, pid in enumerate(self.point3d_ids):
            p = check_uint64(pid, f"track[{self.track_id}].point3d_ids[{i}]")
            if p == INVALID_POINT3D_ID:
                raise ValueError("track member point3d_id cannot equal sentinel 2^64-1")
            if p in seen:
                raise ValueError(f"track {self.track_id}: duplicate member point3d_id {p}")
            seen.add(p)
            norm_pids.append(p)
        self.point3d_ids = norm_pids
        if not _is_trusted_decode():
            self.extensions = active_field_registry().validate_extensions_dict(
                "tracks", self.extensions
            )

    def revalidate(self, registry: FieldRegistry | None = None) -> None:
        """Re-check all field invariants (catches post-construction in-place mutations)."""
        reg = active_field_registry() if registry is None else registry
        check_uint64(self.track_id, "track.track_id")
        if not isinstance(self.point3d_ids, list):
            raise ValueError(f"track {self.track_id}: point3d_ids must be a list")
        for i, pid in enumerate(self.point3d_ids):
            p = check_uint64(pid, f"track[{self.track_id}].point3d_ids[{i}]")
            if p == INVALID_POINT3D_ID:
                raise ValueError("track member point3d_id cannot equal sentinel 2^64-1")
        reg.validate_extensions_dict("tracks", self.extensions)


@dataclass
class ManifestV2:
    """Top-level ``manifest.json`` for a ``colmap4d.v2`` model directory."""

    format: str = FORMAT_NAME
    format_version: int = FORMAT_VERSION
    time_unit: str = TIME_UNIT
    clock_domain: str | None = None
    time_convention: str | None = None
    length_unit: str = DEFAULT_LENGTH_UNIT
    meters_per_unit: float | None = None
    tables: dict[str, str] = field(
        default_factory=lambda: {
            "cameras": "cameras.bin",
            "images": "images.bin",
            "points3D": "points3D.bin",
            "tracks": "tracks.bin",
        }
    )
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.format != FORMAT_NAME:
            raise FormatMismatchError(
                f"expected manifest format {FORMAT_NAME!r}, got {self.format!r}"
            )
        if (
            _is_bool_like(self.format_version)
            or type(self.format_version) is not int
            or (self.format_version != FORMAT_VERSION)
        ):
            raise FormatMismatchError(
                f"unsupported colmap4d.v2 format_version {self.format_version!r} "
                f"(expected {FORMAT_VERSION})"
            )
        if self.time_unit != TIME_UNIT:
            raise ValueError(f"manifest.time_unit must be {TIME_UNIT!r}, got {self.time_unit!r}")
        self.clock_domain = check_optional_nonempty_str(self.clock_domain, "manifest.clock_domain")
        self.time_convention = check_optional_nonempty_str(
            self.time_convention, "manifest.time_convention"
        )
        if not isinstance(self.length_unit, str) or not self.length_unit.strip():
            raise ValueError(
                f"manifest.length_unit must be non-empty string, got {self.length_unit!r}"
            )
        self.meters_per_unit = check_positive_finite_float_or_none(
            self.meters_per_unit, "manifest.meters_per_unit"
        )
        required_tables = {"cameras", "images", "points3D", "tracks"}
        optional_tables = {"sensors"}
        if not isinstance(self.tables, dict):
            raise ValueError(f"manifest.tables must be a dict, got {type(self.tables).__name__}")
        table_keys = set(self.tables.keys())
        missing_tables = required_tables - table_keys
        unknown_tables = table_keys - (required_tables | optional_tables)
        if missing_tables or unknown_tables:
            raise ValueError(
                f"manifest.tables must define required {sorted(required_tables)} and optional "
                f"{sorted(optional_tables)} only, got {self.tables!r}"
            )
        norm_tables: dict[str, str] = {}
        seen_paths: set[str] = set()
        for k, rel in self.tables.items():
            norm_rel = _validate_relpath(rel)
            if norm_rel == "manifest.json":
                raise ValueError(f"manifest.tables[{k!r}] cannot collide with 'manifest.json'")
            if norm_rel in seen_paths:
                raise ValueError(f"manifest.tables has duplicate/colliding table path {norm_rel!r}")
            seen_paths.add(norm_rel)
            norm_tables[k] = norm_rel
        self.tables = norm_tables

    def revalidate(self) -> None:
        """Re-check all manifest invariants (catches post-construction in-place mutations)."""
        self.__post_init__()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out.update(
            {
                "format": self.format,
                "format_version": self.format_version,
                "time_unit": self.time_unit,
                "clock_domain": self.clock_domain,
                "time_convention": self.time_convention,
                "length_unit": self.length_unit,
                "meters_per_unit": self.meters_per_unit,
                "tables": dict(self.tables),
            }
        )
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ManifestV2:
        if not isinstance(raw, dict):
            raise FormatMismatchError("manifest.json must be a JSON object")
        known = {
            "format",
            "format_version",
            "time_unit",
            "clock_domain",
            "time_convention",
            "length_unit",
            "meters_per_unit",
            "tables",
        }
        if raw.get("format") != FORMAT_NAME:
            raise FormatMismatchError(
                f"manifest.json is not {FORMAT_NAME!r} (got {raw.get('format')!r})"
            )
        extra = {k: v for k, v in raw.items() if k not in known}
        return cls(
            format=raw["format"],
            format_version=raw.get("format_version", -1),
            time_unit=raw.get("time_unit", TIME_UNIT),
            clock_domain=raw.get("clock_domain"),
            time_convention=raw.get("time_convention"),
            length_unit=raw.get("length_unit", DEFAULT_LENGTH_UNIT),
            meters_per_unit=raw.get("meters_per_unit"),
            tables=raw.get("tables", {}),
            extra=extra,
        )
